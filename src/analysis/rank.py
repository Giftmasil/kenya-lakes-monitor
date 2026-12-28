"""Trend tests, validation and the vulnerability ranking (tasks J3-J4, Juliet).

Inputs (only the first is required):
    data/processed/wofs_areas.csv        yearly areas from WOfS (Aneselmus)
    data/processed/jrc_areas.csv         JRC cross-check (Aneselmus)
    outputs/predictions/model_areas.csv  U-Net and baseline areas for 2019 and 2025 (Violet)
    --dahiti-dir                         DAHITI water-level files (Juliet), see dahiti.py

For each lake, using reliable years only:
  - Theil-Sen slope (median slope over all pairs of years; one or two odd years barely move it)
    and the Hamed-Rao modified Mann-Kendall test (is the trend real? p < 0.05), for 1984-2025
    and for 2010-2025. The modified test corrects for autocorrelation: a lake's area this year
    is close to last year's, which makes the plain test report trends as significant too often.
  - trend as % of the lake's median area per year, so big and small lakes compare fairly
  - direction (2010-2025): expanding / shrinking if p < 0.05, otherwise stable
  - checks: does JRC show the same direction (1984-2021)? Do area and DAHITI level move
    together (Spearman r)? How far is the model's 2025 area from WOfS?
  - confidence: high   >= 80% of years 2000-2025 reliable, JRC agrees, and r >= 0.6 where DAHITI exists
                low    < 50% of years 2000-2025 reliable, or JRC disagrees, or r < 0.3
    (2000-2025 because Landsat coverage of East Africa in the late 1980s and 1990s is poor for
    every lake, so counting those years would only measure the archive, not the lake)
                medium everything else
  - rank: by |trend % per year| for 2010-2025, significant trends first; the full-record trend
    is reported alongside

Outputs:
    outputs/results/trends.csv               every lake x window with slope, p-value, etc.
    outputs/results/vulnerability_ranking.csv  contract C5, one row per lake, ranked

Run (CPU, seconds):
    python -m src.analysis.rank --dahiti-dir /content/drive/MyDrive/kenya-lakes/raw/dahiti
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pymannkendall as mk
from scipy.stats import spearmanr, theilslopes

from src.analysis.dahiti import load_all
from src.common import PREDICTIONS, PROCESSED, RESULTS, load_lakes

WINDOWS = {"full": (1984, 2025), "recent": (2010, 2025)}
CONFIDENCE_YEARS = (2000, 2025)
ALPHA = 0.05
MIN_YEARS = 6


def trend(years: np.ndarray, areas: np.ndarray, median_area: float) -> dict:
    """Theil-Sen slope and Hamed-Rao modified Mann-Kendall p-value for one series."""
    if len(years) < MIN_YEARS:
        return {"n_years": len(years), "slope_km2_per_yr": np.nan, "slope_pct_per_yr": np.nan, "p_value": np.nan}
    slope = theilslopes(areas, years)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        p = mk.hamed_rao_modification_test(areas).p
    if np.isnan(p):                      # perfectly smooth series: no noise to model, use the plain test
        p = mk.original_test(areas).p
    return {"n_years": int(len(years)), "slope_km2_per_yr": float(slope),
            "slope_pct_per_yr": float(100 * slope / median_area) if median_area else np.nan, "p_value": float(p)}


def direction(slope: float, p: float) -> str:
    if np.isnan(slope) or np.isnan(p) or p >= ALPHA:
        return "stable"
    return "expanding" if slope > 0 else "shrinking"


def value_near(series: pd.Series, year: int, max_gap: int = 2):
    """Area in `year`, or the nearest reliable year within max_gap years."""
    for gap in range(max_gap + 1):
        for y in (year - gap, year + gap):
            if y in series.index:
                return float(series[y]), int(y)
    return np.nan, None


def confidence(reliable_frac: float, jrc_agrees, validation_r) -> str:
    has_r = validation_r is not None and not np.isnan(validation_r)
    if reliable_frac < 0.5 or jrc_agrees is False or (has_r and validation_r < 0.3):
        return "low"
    if reliable_frac >= 0.8 and jrc_agrees is not False and (not has_r or validation_r >= 0.6):
        return "high"
    return "medium"


def analyse(wofs: pd.DataFrame, jrc: pd.DataFrame | None, model: pd.DataFrame | None,
            levels: dict, lake_types: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    trend_rows, rank_rows = [], []
    for lake_id, g in wofs.groupby("lake_id"):
        g = g.sort_values("year")
        rel = g[g.reliable.astype(str).str.lower() == "true"]
        series = rel.set_index("year").area_km2
        median_area = float(series.median()) if len(series) else np.nan
        y0, y1 = CONFIDENCE_YEARS
        rel_recent = ((g.year >= y0) & (g.year <= y1) & (g.reliable.astype(str).str.lower() == "true")).sum()
        reliable_frac = rel_recent / (y1 - y0 + 1)

        res = {}
        for name, (y0, y1) in WINDOWS.items():
            s = series[(series.index >= y0) & (series.index <= y1)]
            t = trend(s.index.to_numpy(), s.to_numpy(), median_area)
            t["direction"] = direction(t["slope_km2_per_yr"], t["p_value"])
            res[name] = t
            trend_rows.append({"lake_id": lake_id, "source": "wofs", "window": f"{y0}-{y1}", **t})

        jrc_agrees = None
        if jrc is not None and lake_id in set(jrc.lake_id):
            j = jrc[(jrc.lake_id == lake_id) & (jrc.jrc_pct_nodata.fillna(100) < 10)].set_index("year").jrc_any_km2
            w = series[(series.index >= 1984) & (series.index <= 2021)]
            tj = trend(j.index.to_numpy(), j.to_numpy(), float(j.median()) if len(j) else np.nan)
            tw = trend(w.index.to_numpy(), w.to_numpy(), median_area)
            trend_rows.append({"lake_id": lake_id, "source": "jrc", "window": "1984-2021", **tj,
                               "direction": direction(tj["slope_km2_per_yr"], tj["p_value"])})
            if not np.isnan(tj["slope_km2_per_yr"]) and not np.isnan(tw["slope_km2_per_yr"]):
                jrc_agrees = bool(np.sign(tj["slope_km2_per_yr"]) == np.sign(tw["slope_km2_per_yr"])
                                  or direction(tj["slope_km2_per_yr"], tj["p_value"]) == "stable"
                                  or direction(tw["slope_km2_per_yr"], tw["p_value"]) == "stable")

        validation_r = np.nan
        if lake_id in levels:
            both = pd.concat([series, levels[lake_id]], axis=1, join="inner").dropna()
            if len(both) >= 5:
                validation_r = float(spearmanr(both.iloc[:, 0], both.iloc[:, 1]).statistic)

        a2010, y2010 = value_near(series, 2010)
        a2025, y2025 = value_near(series, 2025)
        model_diff = np.nan
        if model is not None:
            m = model[(model.lake_id == lake_id) & (model.method == "unet") & (model.year == 2025)
                      & (model.coverage == "whole_lake")]
            if len(m) and y2025 == 2025 and a2025:
                model_diff = 100 * (float(m.area_km2.iloc[0]) - a2025) / a2025

        conf = confidence(reliable_frac, jrc_agrees, validation_r)
        if lake_types.get(lake_id) == "swamp" and conf == "high":
            conf = "medium"          # WOfS cannot see water under swamp vegetation
        rec = res["recent"]
        rank_rows.append({
            "lake_id": lake_id,
            "area_2010_km2": round(a2010, 1) if not np.isnan(a2010) else np.nan,
            "area_2025_km2": round(a2025, 1) if not np.isnan(a2025) else np.nan,
            "pct_change": round(100 * (a2025 - a2010) / a2010, 1) if a2010 and not np.isnan(a2025) else np.nan,
            "trend_km2_per_yr": round(rec["slope_km2_per_yr"], 3),
            "trend_pct_per_yr": round(rec["slope_pct_per_yr"], 2),
            "trend_p_value": round(rec["p_value"], 4),
            "direction": rec["direction"],
            "full_record_direction": res["full"]["direction"],
            "model_vs_wofs_diff_pct": round(model_diff, 1) if not np.isnan(model_diff) else np.nan,
            "validation_r": round(validation_r, 2) if not np.isnan(validation_r) else np.nan,
            "jrc_agrees": jrc_agrees,
            "reliable_years_2000_2025_pct": round(100 * reliable_frac),
            "confidence": conf,
        })

    ranking = pd.DataFrame(rank_rows)
    ranking["_sig"] = ranking.direction != "stable"
    ranking["_mag"] = ranking.trend_pct_per_yr.abs().fillna(0)
    ranking = ranking.sort_values(["_sig", "_mag"], ascending=False).drop(columns=["_sig", "_mag"])
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    return pd.DataFrame(trend_rows), ranking


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dahiti-dir", default=None)
    args = ap.parse_args()

    wofs = pd.read_csv(PROCESSED / "wofs_areas.csv")
    jrc_path, model_path = PROCESSED / "jrc_areas.csv", PREDICTIONS / "model_areas.csv"
    jrc = pd.read_csv(jrc_path) if jrc_path.exists() else None
    model = pd.read_csv(model_path) if model_path.exists() else None
    for name, df in (("jrc_areas.csv", jrc), ("model_areas.csv", model)):
        if df is None:
            print(f"note: {name} not found yet; that check is skipped")
    levels = load_all(args.dahiti_dir)
    print(f"DAHITI levels found for: {', '.join(levels) or 'none'}")
    types = dict(load_lakes()[["lake_id", "type"]].itertuples(index=False))

    trends, ranking = analyse(wofs, jrc, model, levels, types)
    RESULTS.mkdir(parents=True, exist_ok=True)
    trends.round(4).to_csv(RESULTS / "trends.csv", index=False)
    ranking.to_csv(RESULTS / "vulnerability_ranking.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(ranking.to_string(index=False))
    print(f"\n-> {RESULTS / 'trends.csv'} and {RESULTS / 'vulnerability_ranking.csv'}")


if __name__ == "__main__":
    main()
