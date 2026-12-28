"""Shared settings and helpers used by every stage of the project.

Keep project-wide numbers here (years, bands, thresholds) so that every script
uses the same values. If you change one, note it in docs/decisions.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LAKES_GEOJSON = REPO / "data" / "lakes" / "lakes.geojson"
PROCESSED = REPO / "data" / "processed"
RESULTS = REPO / "outputs" / "results"
FIGURES = REPO / "outputs" / "figures"
PREDICTIONS = REPO / "outputs" / "predictions"

# --------------------------------------------------------------------------
# Baseline record (WOfS)
# --------------------------------------------------------------------------
FIRST_YEAR, LAST_YEAR = 1984, 2025
WATER_FREQ = 0.5            # pixel is water if wet in >= 50% of the year's clear looks
MAX_PCT_UNOBSERVED = 5.0    # year unreliable if more of the lake footprint had no clear look
MIN_MEDIAN_CLEAR = 3        # ... or if the median pixel had fewer clear looks than this
WOFS_PIXEL_M2 = 900.0       # EPSG:6933 is equal-area with 30 m pixels

# --------------------------------------------------------------------------
# Sentinel-2 model data
# --------------------------------------------------------------------------
S2_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]   # blue, green, red, NIR, SWIR1, SWIR2
GREEN, SWIR1 = 1, 4                                  # positions in S2_BANDS (for MNDWI)
TRAIN_YEARS = [2019, 2020, 2021]                     # years with JRC monthly labels
MAP_YEARS = [2019, 2025]                             # years the model maps for every lake
EXPORT_CRS = "EPSG:32637"                            # UTM 37N, 10 m pixels for all lakes
PIXEL_M2 = 100.0                                     # 10 m x 10 m
CHIP = 256                                           # chip size in pixels (2.56 km)
IGNORE = 255                                         # label value meaning "unknown, ignore"
# Lakes used for cross-validation and the final model; nakuru, magadi, ol_bolossat are the final test.
DEV_LAKES = ["baringo", "naivasha", "elementaita", "turkana", "bogoria", "solai"]
CLOUD_SCORE_MIN = 0.60                               # Cloud Score+ cs_cdf threshold

# Turkana is too large to export at 10 m, so the model only uses its south basin.
TURKANA_SOUTH_BOX = (36.35, 2.35, 36.75, 2.75)       # lon_min, lat_min, lon_max, lat_max

MIN_BLOB_KM2 = 0.5   # model maps: drop water patches smaller than this (ponds, noise)


def load_lakes():
    """Return the 9 study lakes as a GeoDataFrame in EPSG:4326."""
    import geopandas as gpd

    return gpd.read_file(LAKES_GEOJSON)


def lake_region(lake_row):
    """Polygon the model works on: the lake outline, cut to the south basin for Turkana."""
    from shapely.geometry import box

    geom = lake_row.geometry
    if lake_row.lake_id == "turkana":
        geom = geom.intersection(box(*TURKANA_SOUTH_BOX))
    return geom


def reproject(geom, src="EPSG:4326", dst="EPSG:6933"):
    """Reproject a shapely geometry between coordinate systems."""
    import shapely
    from pyproj import Transformer

    t = Transformer.from_crs(src, dst, always_xy=True)
    return shapely.transform(geom, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))


def keep_connected(water: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Keep only the water patches that touch `core` (the lake's main body).

    water, core: boolean arrays of the same shape. Patches are 8-connected.
    """
    from scipy import ndimage

    labels, n = ndimage.label(water, structure=np.ones((3, 3), bool))
    if n == 0:
        return np.zeros_like(water, dtype=bool)
    keep = np.unique(labels[core & water])
    keep = keep[keep > 0]
    return np.isin(labels, keep)


def drop_small_blobs(water: np.ndarray, min_pixels: int) -> np.ndarray:
    """Remove water patches smaller than `min_pixels` (8-connected)."""
    from scipy import ndimage

    labels, n = ndimage.label(water, structure=np.ones((3, 3), bool))
    if n == 0:
        return np.zeros_like(water, dtype=bool)
    sizes = np.bincount(labels.ravel())
    big = np.flatnonzero(sizes >= min_pixels)
    big = big[big > 0]
    return np.isin(labels, big)


def mndwi(img: np.ndarray) -> np.ndarray:
    """MNDWI = (green - SWIR1) / (green + SWIR1) for an array shaped (6, H, W)."""
    g = img[GREEN].astype("float32")
    s = img[SWIR1].astype("float32")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (g - s) / (g + s)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
