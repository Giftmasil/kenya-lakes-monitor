"""Google Earth Engine helpers shared by the JRC cross-check and the Sentinel-2 export.

Earth Engine only runs under a UoN account that has access to the team's Cloud project.
In Colab:
    import ee; ee.Authenticate(); ee.Initialize(project="kenya-lakes-monitor")
"""
from __future__ import annotations

import ee

from src.common import CLOUD_SCORE_MIN, IGNORE, S2_BANDS

PROJECT = "kenya-lakes-monitor"


def init():
    """Initialise Earth Engine (authenticate first if needed)."""
    try:
        ee.Initialize(project=PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=PROJECT)


def to_ee(geom) -> ee.Geometry:
    """Shapely geometry in EPSG:4326 -> ee.Geometry."""
    return ee.Geometry(geom.__geo_interface__)


def s2_composite(region: ee.Geometry, year: int) -> ee.Image:
    """Median Sentinel-2 L2A composite of 1 Jan - 1 Mar (dry season), clouds removed with Cloud Score+.

    Returns the 6 model bands (B2 B3 B4 B8 B11 B12) as UINT16 surface reflectance x 10000.
    Pixels with no clear image are masked (they export as 0).
    """
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterBounds(region)
          .filterDate(f"{year}-01-01", f"{year}-03-01")
          .linkCollection(cs, ["cs_cdf"])
          .map(lambda img: img.updateMask(img.select("cs_cdf").gte(CLOUD_SCORE_MIN))))
    return s2.select(S2_BANDS).median().toUint16()


def jrc_label(year: int) -> ee.Image:
    """Water label for Jan-Feb of `year` from JRC Global Surface Water monthly history (1984-2021).

    JRC 'water' band: 0 = no observation, 1 = not water, 2 = water.
    Label: 1 = water in any observed month, 0 = observed and never water, 255 = never observed.
    """
    months = (ee.ImageCollection("JRC/GSW1_4/MonthlyHistory")
              .filter(ee.Filter.calendarRange(year, year, "year"))
              .filter(ee.Filter.calendarRange(1, 2, "month")))
    water = months.map(lambda m: m.select("water").eq(2)).max()
    observed = months.map(lambda m: m.select("water").gt(0)).max()
    return water.where(observed.eq(0), IGNORE).unmask(IGNORE).rename("label").toUint16()
