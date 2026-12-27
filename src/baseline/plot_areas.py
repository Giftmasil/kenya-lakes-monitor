"""Charts of the baseline record (task A5, Aneselmus).

Draws one small chart per lake: WOfS yearly area (reliable years as filled dots joined by a
line, unreliable years as hollow dots) and, if available, JRC permanent + seasonal water.

Output: outputs/figures/wofs_areas_all_lakes.png
Run:    python -m src.baseline.plot_areas
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import FIGURES, PROCESSED, load_lakes  # noqa: E402

WOFS_C, JRC_C, TEXT2, GRID = "#257de0", "#f47230", "#666666", "#e6e6e6"


def plot(wofs: pd.DataFrame, jrc: pd.DataFrame | None, out):
    names = dict(load_lakes()[["lake_id", "name"]].itertuples(index=False))
    lakes = sorted(wofs.lake_id.unique())
    cols = 3
    rows = int(np.ceil(len(lakes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows), squeeze=False)
    for ax, lake in zip(axes.flat, lakes):
        g = wofs[wofs.lake_id == lake].sort_values("year")
        ok = g.reliable.astype(str).str.lower() == "true"
        y = g.area_km2.where(ok)
        ax.plot(g.year, y, color=WOFS_C, lw=2, label="WOfS (reliable years)")
        ax.plot(g.year[ok], g.area_km2[ok], "o", color=WOFS_C, ms=3.5, mec="white", mew=0.5)
        ax.plot(g.year[~ok], g.area_km2[~ok], "o", mfc="none", mec=WOFS_C, ms=3.5, alpha=0.6,
                label="WOfS (unreliable)")
        if jrc is not None and lake in set(jrc.lake_id):
            j = jrc[(jrc.lake_id == lake) & (jrc.jrc_pct_nodata.fillna(100) < 10)].sort_values("year")
            ax.plot(j.year, j.jrc_any_km2, color=JRC_C, lw=1.5, alpha=0.9, label="JRC (permanent + seasonal)")
        ax.set_title(names.get(lake, lake), fontsize=10)
        ax.set_xlim(1983, 2026)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
        ax.set_ylabel("km²", color=TEXT2, fontsize=8)
    for ax in list(axes.flat)[len(lakes):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Yearly open-water area of the nine study lakes, 1984–2025", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


def main():
    wofs = pd.read_csv(PROCESSED / "wofs_areas.csv")
    jrc_path = PROCESSED / "jrc_areas.csv"
    plot(wofs, pd.read_csv(jrc_path) if jrc_path.exists() else None, FIGURES / "wofs_areas_all_lakes.png")


if __name__ == "__main__":
    main()
