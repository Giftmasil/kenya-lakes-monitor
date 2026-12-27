"""Hand-corrected test set: 40 test chips whose labels a person has checked and fixed.

Task M5 / J2 (Melissa with Juliet). JRC labels are often wrong exactly on the hard test
lakes (salt crust at Magadi, algae at Nakuru, vegetation at Ol Bolossat), so we check 40
test chips by eye and correct them. Scores on this set are the most trustworthy ones.

Workflow (all in notebooks/04_hand_correct.ipynb):
  1. pick_chips()   chooses 40 mixed land/water chips from the 3 test lakes (fixed seed)
  2. show(i)        draws chip i: true colour, false colour, JRC label, MNDWI, current fix
  3. you write one entry per chip in docs/hand_labels.json, e.g.
        "nakuru_2021_512_768": {"source": "mndwi", "threshold": 0.1,
                                "add": [[0, 60, 200, 256]], "remove": [], "ignore": []}
     source    : "jrc" (keep JRC's label as the starting point) or "mndwi" (start from MNDWI > threshold)
     add       : boxes [row_start, row_end, col_start, col_end] to set to water
     remove    : boxes to set to land
     ignore    : boxes you cannot decide (set to 255, not scored)
     Rows/cols are pixel positions 0-256 inside the chip (each pixel is 10 m).
  4. build()        applies every fix and writes {data_dir}/chips/test_hand/test_hand.npz
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import IGNORE, REPO, mndwi

LABELS_JSON = REPO / "docs" / "hand_labels.json"
N_CHIPS = 40
SEED = 7


def pick_chips(manifest: pd.DataFrame, n: int = N_CHIPS, seed: int = SEED) -> pd.DataFrame:
    """n test chips with 5-95% water, spread evenly over the test lakes, latest training year."""
    test = manifest[(manifest.split == "test") & manifest.pct_water.between(5, 95)]
    test = test[test.year == test.year.max()]
    lakes = sorted(test.lake_id.unique())
    per_lake = int(np.ceil(n / max(len(lakes), 1)))
    picked = [g.sample(min(per_lake, len(g)), random_state=seed) for _, g in test.groupby("lake_id")]
    return pd.concat(picked).head(n).reset_index(drop=True) if picked else test.head(0)


def load_chip(data_dir: Path, row: pd.Series):
    with np.load(Path(data_dir) / "chips" / row.file) as z:
        return z["img"][row["index"]], z["lbl"][row["index"]]


def apply_fix(img: np.ndarray, jrc: np.ndarray, fix: dict) -> np.ndarray:
    """Return the corrected label for one chip."""
    if fix.get("source", "jrc") == "mndwi":
        lbl = (mndwi(img) > float(fix.get("threshold", 0.0))).astype(np.uint8)
    else:
        lbl = jrc.copy()
    for key, value in (("add", 1), ("remove", 0), ("ignore", IGNORE)):
        for r0, r1, c0, c1 in fix.get(key, []):
            lbl[r0:r1, c0:c1] = value
    lbl[(img == 0).all(axis=0)] = IGNORE
    return lbl.astype(np.uint8)


def rgb(img: np.ndarray, bands=(2, 1, 0), vmax=2500):
    return np.clip(np.stack([img[b] for b in bands], -1) / vmax, 0, 1)


def show(data_dir, chips: pd.DataFrame, i: int, fixes: dict | None = None):
    import matplotlib.pyplot as plt

    row = chips.iloc[i]
    img, jrc = load_chip(data_dir, row)
    fix = (fixes or {}).get(row.chip_id)
    panels = [("True colour", rgb(img), None),
              ("False colour (SWIR1, NIR, green)", rgb(img, (4, 3, 1), 4000), None),
              ("JRC label (blue = water)", np.where(jrc == IGNORE, np.nan, jrc), "Blues"),
              ("MNDWI", mndwi(img), "RdBu")]
    if fix:
        lbl = apply_fix(img, jrc, fix)
        panels.append(("Your corrected label", np.where(lbl == IGNORE, np.nan, lbl), "Blues"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.3))
    for ax, (title, arr, cmap) in zip(axes, panels):
        ax.imshow(arr, cmap=cmap, vmin=(-0.6 if title == "MNDWI" else None), vmax=(0.6 if title == "MNDWI" else None))
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(0, 257, 64))
        ax.set_yticks(range(0, 257, 64))
        ax.grid(color="white", lw=0.4, alpha=0.6)
    fig.suptitle(f"{i}: {row.chip_id}   ({row.lake_id}, {row.pct_water}% water in JRC)", fontsize=10)
    plt.tight_layout()
    plt.show()


def load_fixes(path=LABELS_JSON) -> dict:
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def save_fixes(fixes: dict, path=LABELS_JSON):
    Path(path).write_text(json.dumps(fixes, indent=1, sort_keys=True))


def build(data_dir, chips: pd.DataFrame, fixes: dict) -> Path:
    """Apply the fixes and save the hand-corrected test set. Chips without a fix are skipped."""
    imgs, lbls, ids, lakes = [], [], [], []
    for _, row in chips.iterrows():
        if row.chip_id not in fixes:
            continue
        img, jrc = load_chip(data_dir, row)
        imgs.append(img)
        lbls.append(apply_fix(img, jrc, fixes[row.chip_id]))
        ids.append(row.chip_id)
        lakes.append(row.lake_id)
    if not imgs:
        raise SystemExit("No corrected chips yet: add entries to docs/hand_labels.json first.")
    out = Path(data_dir) / "chips" / "test_hand" / "test_hand.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, img=np.stack(imgs), lbl=np.stack(lbls), chip_id=np.array(ids), lake_id=np.array(lakes))
    print(f"saved {len(imgs)} hand-corrected chips -> {out}")
    return out
