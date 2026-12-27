"""Report figures for the results (task J5, Juliet).

    outputs/figures/ranking.png         trend (% of median area per year, 2010-2025) per lake
    outputs/figures/validation.png      WOfS area vs DAHITI water level, per lake with data
    outputs/figures/model_vs_wofs.png   2019 and 2025 areas: WOfS vs U-Net vs MNDWI baselines

Run after src.analysis.rank:
    python -m src.analysis.figures --dahiti-dir /content/drive/MyDrive/kenya-lakes/raw/dahiti
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analysis.dahiti import load_all  # noqa: E402
from src.common import FIGURES, PREDICTIONS, PROCESSED, RESULTS, load_lakes  # noqa: E402

DIR_COLORS = {"expanding": "#257de0", "shrinking": "#f47230", "stable": "#9c9c9c"}
TEXT2, GRID = "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.set_axisbelow(True)


def ranking_chart(ranking: pd.DataFrame, names: dict):
    r = ranking.sort_values("trend_pct_per_yr")
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(r) + 1.2))
    colors = [DIR_COLORS.get(d, "#9c9c9c") for d in r.direction]
    ax.barh([names.get(x, x) for x in r.lake_id], r.trend_pct_per_yr, color=colors, height=0.6)
    for y, (v, conf) in enumerate(zip(r.trend_pct_per_yr, r.confidence)):
        if not np.isnan(v):
            ax.text(v + (0.15 if v >= 0 else -0.15), y, f"{v:+.1f}%  ({conf})", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8, color="#191919")
    ax.axvline(0, color="#bbbbbb", lw=1)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("Trend in open-water area, 2010–2025 (% of median area per year)", color=TEXT2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in DIR_COLORS.values()]
    ax.legend(handles, [k.capitalize() for k in DIR_COLORS], frameon=False, loc="lower right", fontsize=8)
    lo, hi = np.nanmin(r.trend_pct_per_yr), np.nanmax(r.trend_pct_per_yr)
    pad = max(abs(lo), abs(hi)) * 0.45 + 0.5
    ax.set_xlim(min(lo, 0) - (pad if lo < 0 else 0.2), max(hi, 0) + (pad if hi > 0 else 0.2))
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "ranking.png", dpi=150)
    plt.close(fig)


def validation_chart(wofs: pd.DataFrame, levels: dict, names: dict):
    lakes = [lk for lk in levels if lk in set(wofs.lake_id)]
    if not lakes:
        print("no DAHITI files: validation.png skipped")
        return
    fig, axes = plt.subplots(1, len(lakes), figsize=(3.6 * len(lakes), 3.4), squeeze=False)
    for ax, lake in zip(axes[0], lakes):
        g = wofs[(wofs.lake_id == lake) & (wofs.reliable.astype(str).str.lower() == "true")].set_index("year")
        both = pd.concat([g.area_km2, levels[lake]], axis=1, join="inner").dropna()
        ax.scatter(both.iloc[:, 1], both.iloc[:, 0], s=22, color="#257de0", edgecolor="white", lw=0.6)
        if len(both) >= 5:
            r = both.corr(method="spearman").iloc[0, 1]
            ax.set_title(f"{names.get(lake, lake)} (Spearman r = {r:.2f})", fontsize=9)
        else:
            ax.set_title(names.get(lake, lake), fontsize=9)
        ax.set_xlabel("DAHITI water level (m)", color=TEXT2, fontsize=8)
        ax.set_ylabel("WOfS area (km²)", color=TEXT2, fontsize=8)
        ax.grid(color=GRID, lw=0.8)
        _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "validation.png", dpi=150)
    plt.close(fig)


def model_chart(wofs: pd.DataFrame, model: pd.DataFrame, names: dict):
    m = model[model.coverage == "whole_lake"]
    if m.empty:
        print("no model areas: model_vs_wofs.png skipped")
        return
    w = wofs.set_index(["lake_id", "year"]).area_km2
    lakes = sorted(m.lake_id.unique())
    methods = [("wofs", "WOfS", "#9c9c9c"), ("unet", "U-Net", "#257de0"),
               ("mndwi_zero", "MNDWI > 0", "#f47230"), ("mndwi_otsu", "MNDWI Otsu", "#00b894")]
    years = sorted(m.year.unique())
    fig, axes = plt.subplots(1, len(years), figsize=(6.5 * len(years), 3.8), squeeze=False)
    width = 0.2
    for ax, year in zip(axes[0], years):
        x = np.arange(len(lakes))
        for k, (key, label, color) in enumerate(methods):
            if key == "wofs":
                vals = [w.get((lk, year), np.nan) for lk in lakes]
            else:
                sel = m[(m.year == year) & (m.method == key)].set_index("lake_id").area_km2
                vals = [sel.get(lk, np.nan) for lk in lakes]
            ax.bar(x + (k - 1.5) * width, vals, width * 0.9, color=color, label=label)
        ax.set_xticks(x, [names.get(lk, lk).replace("Lake ", "") for lk in lakes], rotation=30, fontsize=8)
        ax.set_title(f"Jan–Feb {year}", fontsize=10)
        ax.set_ylabel("Open-water area (km²)", color=TEXT2, fontsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        _style(ax)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_vs_wofs.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dahiti-dir", default=None)
    args = ap.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = dict(load_lakes()[["lake_id", "name"]].itertuples(index=False))
    wofs = pd.read_csv(PROCESSED / "wofs_areas.csv")
    ranking_chart(pd.read_csv(RESULTS / "vulnerability_ranking.csv"), names)
    validation_chart(wofs, load_all(args.dahiti_dir), names)
    mp = PREDICTIONS / "model_areas.csv"
    if mp.exists():
        model_chart(wofs, pd.read_csv(mp), names)
    print(f"-> figures in {FIGURES}")


if __name__ == "__main__":
    main()
