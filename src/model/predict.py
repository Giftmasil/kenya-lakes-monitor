"""Map water for every lake in 2019 and 2025 with the U-Net and the baselines (task V5, Violet).

Reads  {data_dir}/raw/s2/{lake_id}/{lake_id}_{year}*.tif  (bands 1-6; a label band is ignored)
Slides a 256 x 256 window over the whole image with overlap and averages the predictions,
so there are no seams at chip edges. Then, inside the lake outline only:
    water = U-Net probability > 0.5, minus patches smaller than 0.5 km2 (ponds, noise)
The same is done for MNDWI > 0 and MNDWI > Otsu threshold so the areas can be compared.

Outputs (contract C4):
    {data_dir}/predictions/{lake_id}_{year}_water.tif   uint8: 0 land, 1 water, 255 no data
    outputs/predictions/model_areas.csv                 lake_id, year, method, area_km2,
                                                        pct_nodata, coverage
Turkana covers only its south basin (coverage = "south_basin"), so its areas are not
comparable with the whole-lake WOfS record.

Run (GPU strongly recommended, ~10-20 minutes):
    python -m src.model.predict --data-dir /content/drive/MyDrive/kenya-lakes --model .../models/final_model.pth
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import torch
from shapely.geometry import mapping
from skimage.filters import threshold_otsu

from src.common import (CHIP, IGNORE, MAP_YEARS, MIN_BLOB_KM2, PIXEL_M2, PREDICTIONS, drop_small_blobs,
                        lake_region, load_lakes, mndwi, reproject)
from src.model.data import normalise
from src.model.evaluate import load_model

STRIDE = 192


@torch.no_grad()
def sliding_probability(model, img, mean, std, device, batch=8):
    """Water probability for a whole (6, H, W) image, averaging overlapping windows."""
    _, h, w = img.shape
    ph, pw = max(h, CHIP), max(w, CHIP)
    ph += (-(ph - CHIP)) % STRIDE
    pw += (-(pw - CHIP)) % STRIDE
    padded = np.zeros((6, ph, pw), img.dtype)
    padded[:, :h, :w] = img
    prob = np.zeros((ph, pw), np.float32)
    count = np.zeros((ph, pw), np.float32)
    windows = [(r, c) for r in range(0, ph - CHIP + 1, STRIDE) for c in range(0, pw - CHIP + 1, STRIDE)]
    for i in range(0, len(windows), batch):
        part = windows[i:i + batch]
        x = np.stack([normalise(padded[:, r:r + CHIP, c:c + CHIP], mean, std) for r, c in part])
        p = torch.sigmoid(model(torch.from_numpy(x).to(device))[:, 0]).cpu().numpy()
        for (r, c), pi in zip(part, p):
            prob[r:r + CHIP, c:c + CHIP] += pi
            count[r:r + CHIP, c:c + CHIP] += 1
    return (prob / np.maximum(count, 1))[:h, :w]


def clean(water, inside, valid):
    water = water & inside & valid
    return drop_small_blobs(water, int(MIN_BLOB_KM2 * 1e6 / PIXEL_M2))


def map_lake(model, mean, std, device, lake, path, out_dir):
    with rasterio.open(path) as src:
        img = src.read(list(range(1, 7))).astype(np.uint16)
        profile, transform, crs = src.profile, src.transform, src.crs
    region = reproject(lake_region(lake), "EPSG:4326", crs)
    inside = rasterio.features.geometry_mask([mapping(region)], img.shape[1:], transform, invert=True)
    valid = ~(img == 0).all(axis=0)

    m = mndwi(img)
    vals = m[inside & valid]
    otsu_t = threshold_otsu(vals) if vals.size > 10 and vals.min() < vals.max() else 0.0
    masks = {
        "unet": clean(sliding_probability(model, img, mean, std, device) > 0.5, inside, valid),
        "mndwi_zero": clean(m > 0, inside, valid),
        "mndwi_otsu": clean(m > otsu_t, inside, valid),
    }

    out = np.where(masks["unet"], 1, 0).astype(np.uint8)
    out[~valid | ~inside] = IGNORE
    profile.update(count=1, dtype="uint8", nodata=IGNORE, compress="deflate")
    tif = out_dir / f"{Path(path).stem.split('-')[0]}_water.tif"
    with rasterio.open(tif, "w", **profile) as dst:
        dst.write(out, 1)

    pct_nodata = round(100 * float((~valid & inside).sum() / max(inside.sum(), 1)), 1)
    return [{"method": k, "area_km2": round(v.sum() * PIXEL_M2 / 1e6, 2), "pct_nodata": pct_nodata}
            for k, v in masks.items()], tif


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--years", nargs="*", type=int, default=MAP_YEARS)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, mean, std = load_model(args.model, device)
    data_dir = Path(args.data_dir)
    out_dir = data_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, lake in load_lakes().iterrows():
        for year in args.years:
            files = sorted(glob.glob(str(data_dir / "raw" / "s2" / lake.lake_id / f"{lake.lake_id}_{year}*.tif")))
            if len(files) != 1:
                print(f"  {lake.lake_id}_{year}: expected 1 file, found {len(files)}; skipped")
                continue
            areas, tif = map_lake(model, mean, std, device, lake, files[0], out_dir)
            for a in areas:
                rows.append({"lake_id": lake.lake_id, "year": year, **a,
                             "coverage": "south_basin" if lake.lake_id == "turkana" else "whole_lake"})
            print(f"  {lake.lake_id} {year}: " + ", ".join(f"{a['method']} {a['area_km2']} km2" for a in areas)
                  + f"  (no data {areas[0]['pct_nodata']}%) -> {tif.name}")

    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PREDICTIONS / "model_areas.csv", index=False)
    print(f"\n-> {PREDICTIONS / 'model_areas.csv'}")


if __name__ == "__main__":
    main()
