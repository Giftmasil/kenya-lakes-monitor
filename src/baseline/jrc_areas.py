"""Cross-check of the WOfS record against JRC Global Surface Water (task A4, Aneselmus).

Uses JRC/GSW1_4/YearlyHistory in Earth Engine (1984-2021). For each lake and year, inside
the lake's search area:
    jrc_permanent_km2 : water all year round                  (waterClass 3)
    jrc_any_km2       : permanent + seasonal water            (waterClass 2 or 3)
    jrc_pct_nodata    : % of the search area with no observation (waterClass 0)

JRC does not keep only the water connected to the lake, so it can be a little higher than
WOfS. What matters for the cross-check is that the two records rise and fall together.

Output: data/processed/jrc_areas.csv
Run (needs Earth Engine access, ~2-5 minutes):
    python -m src.baseline.jrc_areas
"""
from __future__ import annotations

import argparse

import ee
import pandas as pd

from src.common import PROCESSED, load_lakes
from src.ee_utils import init, to_ee

OUT = PROCESSED / "jrc_areas.csv"
YEARS = range(1984, 2022)


def lake_series(geom: ee.Geometry, lake_id: str) -> list[dict]:
    px_km2 = ee.Image.pixelArea().divide(1e6)

    def per_year(img):
        wc = img.select("waterClass")
        stack = ee.Image.cat(
            px_km2.updateMask(wc.eq(3)).rename("perm"),
            px_km2.updateMask(wc.gte(2)).rename("any"),
            px_km2.updateMask(wc.eq(0)).rename("nodata"),
            px_km2.rename("total"),
        )
        s = stack.reduceRegion(ee.Reducer.sum(), geom, scale=30, maxPixels=1e10, tileScale=4)
        return ee.Feature(None, s).set("year", img.get("year"))

    coll = ee.ImageCollection("JRC/GSW1_4/YearlyHistory").filter(ee.Filter.rangeContains("year", 1984, 2021))
    feats = ee.FeatureCollection(coll.map(per_year)).getInfo()["features"]
    rows = []
    for f in feats:
        p = f["properties"]
        total = p.get("total") or 0
        rows.append({
            "lake_id": lake_id,
            "year": int(p["year"]),
            "jrc_permanent_km2": round(p.get("perm") or 0, 2),
            "jrc_any_km2": round(p.get("any") or 0, 2),
            "jrc_pct_nodata": round(100 * (p.get("nodata") or 0) / total, 1) if total else None,
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    init()
    rows = []
    for _, lake in load_lakes().iterrows():
        print(f"{lake.lake_id}: querying JRC...")
        rows += lake_series(to_ee(lake.geometry), lake.lake_id)
    df = pd.DataFrame(rows).sort_values(["lake_id", "year"])
    df.to_csv(args.out, index=False)
    print(f"saved {len(df)} rows -> {args.out}")


if __name__ == "__main__":
    main()
