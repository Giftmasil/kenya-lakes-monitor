"""Report figures for the results (task J5, Juliet).

    outputs/figures/ranking.png         trend (% of median area per year, 2010-2025) per lake
    outputs/figures/validation.png      WOfS area vs DAHITI water level, per lake with data
    outputs/figures/model_vs_wofs.png   2019 and 2025 areas: WOfS vs U-Net vs MNDWI baselines
    outputs/figures/change_maps.png     where open water changed 2019 -> 2025 (U-Net maps, 4 lakes)

Run after src.analysis.rank (and src.model.predict for the change maps):
    python -m src.analysis.figures --dahiti-dir /content/drive/MyDrive/kenya-lakes/raw/dahiti \
        --predictions-dir /content/drive/MyDrive/kenya-lakes/predictions
"""
from __future__ import annotations

import argparse
from pathlib import Path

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
    ncol = min(4, len(lakes))
    nrow = int(np.ceil((len(lakes) + 1) / ncol)) if len(lakes) % ncol == 0 else int(np.ceil(len(lakes) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.8 * nrow), squeeze=False)
    flat = axes.ravel()
    for ax, lake in zip(flat, lakes):
        g = wofs[(wofs.lake_id == lake) & (wofs.reliable.astype(str).str.lower() == "true")].set_index("year")
        both = pd.concat([g.area_km2, levels[lake]], axis=1, join="inner").dropna()
        ax.scatter(both.iloc[:, 1], both.iloc[:, 0], s=16, color="#257de0", edgecolor="white", lw=0.5, zorder=3)
        title = names.get(lake, lake)
        if len(both) >= 5:
            r = both.corr(method="spearman").iloc[0, 1]
            title += f"  (r = {r:.2f}, n = {len(both)})"
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_xlabel("DAHITI mean water level (m)", color=TEXT2, fontsize=8.5)
        ax.set_ylabel("WOfS area (km²)", color=TEXT2, fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(color=GRID, lw=0.8)
        _style(ax)
    for ax in flat[len(lakes):]:
        ax.axis("off")
    if len(flat) > len(lakes):
        flat[len(lakes)].text(0.02, 0.5, "Each dot is one year with a\nreliable WOfS area and at least\none DAHITI observation.\n"
                              "r = Spearman rank correlation.", fontsize=9, color=TEXT2, va="center")
    fig.tight_layout()
    fig.savefig(FIGURES / "validation.png", dpi=200)
    plt.close(fig)


CHANGE_LAKES = ["baringo", "nakuru", "magadi", "ol_bolossat"]
CHANGE_COLORS = ["#ffffff", "#e6e6e6", "#257de0", "#00b894", "#f47230"]   # outside, land, kept, new, lost


def change_chart(pred_dir, names: dict, lakes=CHANGE_LAKES, years=(2019, 2025)):
    """Map where open water was kept, gained or lost between two years, from the U-Net water maps."""
    import rasterio
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    paths = [(lk, Path(pred_dir) / f"{lk}_{years[0]}_water.tif", Path(pred_dir) / f"{lk}_{years[1]}_water.tif") for lk in lakes]
    paths = [p for p in paths if p[1].exists() and p[2].exists()]
    if not paths:
        print("no prediction maps: change_maps.png skipped")
        return
    fig, axes = plt.subplots(1, len(paths), figsize=(3.25 * len(paths), 6.2), squeeze=False)
    for ax, (lake, p0, p1) in zip(axes[0], paths):
        with rasterio.open(p0) as r0, rasterio.open(p1) as r1:
            a, b, px_km2 = r0.read(1), r1.read(1), abs(r0.res[0] * r0.res[1]) / 1e6
            px_m = abs(r0.res[0])
        inside = (a != 255) & (b != 255)
        out = np.zeros(a.shape, np.uint8)
        out[inside] = 1
        out[inside & (a == 1) & (b == 1)] = 2
        out[inside & (a == 0) & (b == 1)] = 3
        out[inside & (a == 1) & (b == 0)] = 4
        rows, cols = np.where(inside.any(1))[0], np.where(inside.any(0))[0]
        out = out[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        ax.imshow(out, cmap=ListedColormap(CHANGE_COLORS), vmin=0, vmax=4, interpolation="nearest")
        km2 = lambda m: m.sum() * px_km2                                     # noqa: E731
        gain, loss = km2(inside & (a == 0) & (b == 1)), km2(inside & (a == 1) & (b == 0))
        fmt = lambda v: "<0.1" if v < 0.05 else f"{v:.1f}"                  # noqa: E731
        ax.set_title(f"{names.get(lake, lake)}\n{km2(a == 1):.1f} → {km2(b == 1):.1f} km²\n"
                     f"gained {fmt(gain)}, lost {fmt(loss)} km²", fontsize=11, color="#191919")
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        h, w = out.shape
        bar = 5000 / px_m                                                    # 5 km scale bar
        ax.set_ylim(h * 1.08, 0)
        ax.plot([w * 0.04, w * 0.04 + bar], [h * 1.03] * 2, color="#191919", lw=2.5, solid_capstyle="butt")
        ax.text(w * 0.07 + bar, h * 1.03, "5 km", va="center", fontsize=9, color="#191919")
    labels = [f"Water in {years[0]} and {years[1]}", f"New water in {years[1]}", f"Water in {years[0]}, land in {years[1]}", "Land in both years"]
    fig.legend(handles=[Patch(color=c, label=lbl) for c, lbl in zip(CHANGE_COLORS[2:] + CHANGE_COLORS[1:2], labels)],
               loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGURES / "change_maps.png", dpi=200)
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
    ap.add_argument("--predictions-dir", default=None, help="folder with {lake}_{year}_water.tif from src.model.predict")
    args = ap.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = dict(load_lakes()[["lake_id", "name"]].itertuples(index=False))
    wofs = pd.read_csv(PROCESSED / "wofs_areas.csv")
    ranking_chart(pd.read_csv(RESULTS / "vulnerability_ranking.csv"), names)
    validation_chart(wofs, load_all(args.dahiti_dir), names)
    mp = PREDICTIONS / "model_areas.csv"
    if mp.exists():
        model_chart(wofs, pd.read_csv(mp), names)
    if args.predictions_dir:
        change_chart(args.predictions_dir, names)
    print(f"-> figures in {FIGURES}")


if __name__ == "__main__":
    main()
