"""Yearly open-water area of each study lake, 1984-2025, from Digital Earth Africa WOfS.

Tasks A1-A3 (Aneselmus). Output follows contract C2: data/processed/wofs_areas.csv

    lake_id, year, area_km2, pct_unobserved, median_clear_looks, reliable

Method (same for every lake and year):
  1. Read the WOfS *annual summary* (water frequency and number of clear looks) inside
     the lake's search area from data/lakes/lakes.geojson. Data is on a 30 m equal-area
     grid (EPSG:6933), so every pixel covers 900 m2. Turkana is read at 90 m (8,100 m2)
     to keep the download manageable.
  2. A pixel is water that year if it was wet in at least half of its clear looks.
  3. Keep only water connected to the lake's main body. The main body ("core") is every
     pixel that was water in at least half of ALL clear looks since 1984 (WOfS all-time
     summary). This drops nearby ponds, rivers and flooded fields.
  4. Reliability: the "footprint" is every pixel that has ever been water (>= 5% of all
     clear looks). A year is unreliable if more than 5% of the footprint had no clear
     look that year, or the median footprint pixel had fewer than 3 clear looks.
     Unreliable years are kept in the file with reliable=False. They are never set to 0;
     if more than half the lake was unobserved, the area is left blank.

Run (from the repo root, takes 5-40 minutes; Turkana is by far the slowest):
    python -m src.baseline.wofs_areas                    # all 9 lakes
    python -m src.baseline.wofs_areas --lakes baringo nakuru
Re-running skips lakes already in the CSV unless you add --overwrite.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from rasterio.merge import merge
from rasterio.warp import transform_bounds
from shapely.geometry import mapping

from src.common import (FIRST_YEAR, LAST_YEAR, MAX_PCT_UNOBSERVED, MIN_MEDIAN_CLEAR, PROCESSED,
                        WATER_FREQ, keep_connected, load_lakes, reproject)

STAC = "https://explorer.digitalearth.africa/stac/search"
S3 = "https://deafrica-services.s3.af-south-1.amazonaws.com/"
OUT = PROCESSED / "wofs_areas.csv"
COLUMNS = ["lake_id", "year", "area_km2", "pct_unobserved", "median_clear_looks", "reliable"]

FOOTPRINT_FREQ = 0.05   # "has ever been water" (same rule as the lake outlines)
MIN_CLEAR_ALLTIME = 20  # ignore all-time pixels with too few clear looks
COARSE_ABOVE_KM2 = 2000  # lakes with a bigger search area are read at COARSE_RES
COARSE_RES = 90
NO_AREA_ABOVE_PCT = 50   # if more than this % of the footprint was unobserved, area is left blank


def stac_items(collection: str, bbox) -> list[dict]:
    """All STAC items of a collection touching bbox (follows 'next' pages)."""
    url = (f"{STAC}?collections={collection}"
           f"&bbox={','.join(f'{v:.4f}' for v in bbox)}&limit=500")
    items = []
    while url:
        page = json.load(urllib.request.urlopen(url, timeout=120))
        items += page["features"]
        url = next((link["href"] for link in page.get("links", []) if link.get("rel") == "next"), None)
    return items


def href(item: dict, key: str) -> str:
    return S3 + item["assets"][key]["href"].split("deafrica-services/")[1]


def read_band(items: list[dict], key: str, bounds_6933, nodata, res: float = 30):
    srcs = [rasterio.open(href(i, key)) for i in items]
    try:
        arr, transform = merge(srcs, bounds=bounds_6933, res=res, nodata=nodata)
    finally:
        for s in srcs:
            s.close()
    return arr[0], transform


def lake_areas(lake) -> list[dict]:
    # Very large lakes (Turkana) are read at 90 m instead of 30 m: 9x less data to download,
    # and for a lake of ~7,000 km2 the area changes by far less than 1%.
    res = COARSE_RES if lake.aoi_area_km2 > COARSE_ABOVE_KM2 else 30
    px_km2 = res * res / 1e6
    bbox = lake.geometry.bounds
    b6933 = transform_bounds("EPSG:4326", "EPSG:6933", *bbox)
    poly6933 = reproject(lake.geometry, "EPSG:4326", "EPSG:6933")

    # all-time summary -> lake core and footprint
    alltime = stac_items("wofs_ls_summary_alltime", bbox)
    if not alltime:
        raise RuntimeError(f"{lake.lake_id}: no WOfS all-time tiles found")
    freq_all, tr = read_band(alltime, "frequency", b6933, np.nan, res)
    clear_all, _ = read_band(alltime, "count_clear", b6933, -999, res)
    shape = freq_all.shape
    inside = rasterio.features.geometry_mask([mapping(poly6933)], shape, tr, invert=True)
    freq_all = np.nan_to_num(freq_all, nan=0.0)
    seen = clear_all >= MIN_CLEAR_ALLTIME
    core = inside & seen & (freq_all >= WATER_FREQ)
    footprint = inside & seen & (freq_all >= FOOTPRINT_FREQ)
    if not core.any():
        raise RuntimeError(f"{lake.lake_id}: no permanent water found inside the outline")

    # annual summaries
    by_year = defaultdict(list)
    for it in stac_items("wofs_ls_summary_annual", bbox):
        by_year[int(it["properties"]["datetime"][:4])].append(it)

    rows = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        if year not in by_year:
            print(f"  {lake.lake_id} {year}: no WOfS data, skipped")
            continue
        freq, _ = read_band(by_year[year], "frequency", b6933, np.nan, res)
        clear, _ = read_band(by_year[year], "count_clear", b6933, -999, res)
        h, w = min(shape[0], freq.shape[0]), min(shape[1], freq.shape[1])   # guard 1-px edge mismatch
        freq, clear = np.nan_to_num(freq[:h, :w], nan=0.0), np.where(clear[:h, :w] < 0, 0, clear[:h, :w])
        water = (freq >= WATER_FREQ) & inside[:h, :w]
        lake_px = keep_connected(water, core[:h, :w])
        fp_clear = clear[footprint[:h, :w]]
        pct_unobs = 100.0 * float(np.mean(fp_clear == 0))
        med_clear = int(np.median(fp_clear))
        rows.append({
            "lake_id": lake.lake_id,
            "year": year,
            # a year where most of the lake was never seen has no meaningful area: leave it blank
            "area_km2": round(lake_px.sum() * px_km2, 2) if pct_unobs < NO_AREA_ABOVE_PCT else None,
            "pct_unobserved": round(pct_unobs, 1),
            "median_clear_looks": med_clear,
            "reliable": bool(pct_unobs < MAX_PCT_UNOBSERVED and med_clear >= MIN_MEDIAN_CLEAR),
        })
        r = rows[-1]
        area_txt = f"{r['area_km2']:8.1f}" if r["area_km2"] is not None else "   blank"
        print(f"  {lake.lake_id} {year}: {area_txt} km2  unobserved {r['pct_unobserved']:5.1f}%  "
              f"{'ok' if r['reliable'] else 'UNRELIABLE'}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lakes", nargs="*", help="lake_ids to run (default: all)")
    ap.add_argument("--overwrite", action="store_true", help="recompute lakes already in the CSV")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    lakes = load_lakes()
    if args.lakes:
        lakes = lakes[lakes.lake_id.isin(args.lakes)]
    done = pd.read_csv(args.out) if os.path.exists(args.out) else pd.DataFrame(columns=COLUMNS)

    env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "AWS_NO_SIGN_REQUEST": "YES",
           "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2"}
    if os.environ.get("CURL_CA_BUNDLE"):          # only needed behind a proxy; Colab doesn't need it
        env["CURL_CA_BUNDLE"] = env["GDAL_CURL_CA_BUNDLE"] = os.environ["CURL_CA_BUNDLE"]
    with rasterio.Env(**env):
        for _, lake in lakes.iterrows():
            if lake.lake_id in set(done.lake_id) and not args.overwrite:
                print(f"{lake.lake_id}: already done, skipping (use --overwrite to redo)")
                continue
            print(f"{lake.lake_id}: reading WOfS...")
            rows = pd.DataFrame(lake_areas(lake), columns=COLUMNS)
            done = pd.concat([done[done.lake_id != lake.lake_id], rows], ignore_index=True)
            done.sort_values(["lake_id", "year"]).to_csv(args.out, index=False)   # save after each lake
            print(f"{lake.lake_id}: saved {len(rows)} years -> {args.out}")


if __name__ == "__main__":
    main()
