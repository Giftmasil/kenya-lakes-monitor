"""Cut the exported Sentinel-2 + label GeoTIFFs into 256 x 256 training chips.

Tasks M3 and M4 (Melissa). Reads  {data_dir}/raw/s2/{lake_id}/{lake_id}_{year}*.tif
(training years only, the files that have a 7th label band) and writes:

    {data_dir}/chips/{split}/{lake_id}_{year}.npz
        img   : (N, 6, 256, 256) uint16   B2 B3 B4 B8 B11 B12, reflectance x 10000
        lbl   : (N, 256, 256)    uint8    0 land, 1 water, 255 unknown/ignore
        rows, cols : top-left pixel of each chip in the source GeoTIFF
    data/chips/manifest.csv  (small, committed to GitHub)
        chip_id, lake_id, year, split, file, index, row, col, pct_water, pct_nodata

One .npz per lake-year instead of thousands of small files, because Google Drive is very
slow with many small files. (This replaces the per-chip GeoTIFFs in contract C3; see
docs/decisions.md.)

Cleaning rules:
  - a pixel is "no data" if all 6 bands are 0 (cloud everywhere, or outside the lake area);
    its label is set to 255 so the model ignores it
  - drop chips with more than 20% no-data pixels or more than 50% unknown labels
  - train split only: keep every mixed chip (1-99% water) but only 25% of the chips that
    are all land or all water, so the model sees plenty of shorelines
  - val/test: keep every valid chip, so test scores and test areas are not biased

Run (CPU is fine, a few minutes):
    python -m src.dataset.make_chips --data-dir /content/drive/MyDrive/kenya-lakes
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from src.common import CHIP, IGNORE, REPO, TRAIN_YEARS, load_lakes

MAX_NODATA = 0.20
MAX_UNKNOWN = 0.50
KEEP_PURE = 0.25
SEED = 42


def tile_array(img: np.ndarray, lbl: np.ndarray, size: int = CHIP):
    """Yield (row, col, img_chip, lbl_chip) for every full, non-overlapping size x size window.

    Also marks no-data pixels (all bands 0) as IGNORE in the label.
    """
    nodata = (img == 0).all(axis=0)
    lbl = np.where(nodata, IGNORE, lbl).astype(np.uint8)
    h, w = lbl.shape
    for r in range(0, h - size + 1, size):
        for c in range(0, w - size + 1, size):
            yield r, c, img[:, r:r + size, c:c + size], lbl[r:r + size, c:c + size]


def chip_stats(img_chip: np.ndarray, lbl_chip: np.ndarray):
    """Return (pct_nodata, pct_unknown, pct_water) for one chip. pct_water is over known pixels."""
    nodata = (img_chip == 0).all(axis=0).mean()
    known = lbl_chip != IGNORE
    unknown = 1 - known.mean()
    water = (lbl_chip[known] == 1).mean() if known.any() else 0.0
    return float(nodata), float(unknown), float(water)


def select_chips(stats, split: str, rng: np.random.Generator):
    """Indices of chips to keep, following the cleaning rules in the module docstring."""
    keep = []
    for i, (nodata, unknown, water) in enumerate(stats):
        if nodata > MAX_NODATA or unknown > MAX_UNKNOWN:
            continue
        pure = water < 0.01 or water > 0.99
        if split == "train" and pure and rng.random() > KEEP_PURE:
            continue
        keep.append(i)
    return keep


def process_file(path: str, lake_id: str, year: int, split: str, out_dir: Path, rng):
    with rasterio.open(path) as src:
        if src.count < 7:
            print(f"  {Path(path).name}: no label band, skipped (map-only year)")
            return []
        data = src.read()
    img, lbl = data[:6].astype(np.uint16), data[6].astype(np.uint8)
    chips = list(tile_array(img, lbl))
    stats = [chip_stats(ci, cl) for _, _, ci, cl in chips]
    keep = select_chips(stats, split, rng)
    if not keep:
        print(f"  {Path(path).name}: no usable chips")
        return []

    stem = Path(path).stem                      # e.g. baringo_2019 or baringo_2019-0000000000-0000000000
    out = out_dir / split / f"{stem}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        img=np.stack([chips[i][2] for i in keep]),
        lbl=np.stack([chips[i][3] for i in keep]),
        rows=np.array([chips[i][0] for i in keep]),
        cols=np.array([chips[i][1] for i in keep]),
    )
    rows = []
    for j, i in enumerate(keep):
        r, c = chips[i][0], chips[i][1]
        rows.append({"chip_id": f"{stem}_{r}_{c}", "lake_id": lake_id, "year": year, "split": split,
                     "file": f"{split}/{stem}.npz", "index": j, "row": r, "col": c,
                     "pct_water": round(100 * stats[i][2], 1), "pct_nodata": round(100 * stats[i][0], 1)})
    print(f"  {Path(path).name}: {len(keep)} chips kept of {len(chips)} -> {out}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder holding raw/s2/ (e.g. the shared Drive folder)")
    ap.add_argument("--manifest", default=str(REPO / "data" / "chips" / "manifest.csv"))
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    rng = np.random.default_rng(SEED)
    rows = []
    for _, lake in load_lakes().iterrows():
        for year in TRAIN_YEARS:
            files = sorted(glob.glob(str(data_dir / "raw" / "s2" / lake.lake_id / f"{lake.lake_id}_{year}*.tif")))
            if not files:
                print(f"  {lake.lake_id}_{year}: file not found in raw/s2/{lake.lake_id}/")
            for f in files:
                rows += process_file(f, lake.lake_id, year, lake.split, data_dir / "chips", rng)

    man = pd.DataFrame(rows)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(args.manifest, index=False)
    man.to_csv(data_dir / "chips" / "manifest.csv", index=False)
    if len(man):
        print("\nChips per split and lake:")
        print(man.groupby(["split", "lake_id"]).size().to_string())
    print(f"\nmanifest -> {args.manifest} and {data_dir / 'chips' / 'manifest.csv'}")


if __name__ == "__main__":
    main()
