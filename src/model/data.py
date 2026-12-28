"""Loading chips for the U-Net (task V1). Needs PyTorch (requirements-ml.txt)."""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.common import IGNORE


def load_npz(files) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate img/lbl arrays from several .npz chip files."""
    imgs, lbls = [], []
    for f in files:
        with np.load(f) as z:
            imgs.append(z["img"])
            lbls.append(z["lbl"])
    if not imgs:
        raise FileNotFoundError(f"no chip files in {files}")
    return np.concatenate(imgs), np.concatenate(lbls)


def load_split(chips_dir, split: str):
    files = sorted(glob.glob(str(Path(chips_dir) / split / "*.npz")))
    if not files:
        raise FileNotFoundError(f"no .npz chips in {Path(chips_dir) / split}")
    return load_npz(files)


def load_lake_chips(chips_dir, lake_ids) -> dict:
    """{lake_id: (imgs, lbls)} for the given lakes, from the train/ and val/ chip folders.

    Chip files are named {lake_id}_{year}.npz (or with an Earth Engine split suffix).
    Test-lake chips (test/) are deliberately not searched.
    """
    out = {}
    for lake in lake_ids:
        pat = re.compile(rf"^{re.escape(lake)}_\d{{4}}")
        files = sorted(f for split in ("train", "val")
                       for f in glob.glob(str(Path(chips_dir) / split / "*.npz")) if pat.match(Path(f).name))
        if not files:
            raise FileNotFoundError(f"no chips for {lake} in {chips_dir}/train or /val")
        out[lake] = load_npz(files)
    return out


def band_stats(imgs: np.ndarray):
    """Per-band mean and std of reflectance (0-1) over valid pixels, from a sample of chips."""
    sample = imgs[:: max(1, len(imgs) // 200)].astype(np.float32) / 10000.0
    valid = ~(sample == 0).all(axis=1)                   # (N, H, W)
    x = np.clip(sample.transpose(1, 0, 2, 3)[:, valid], 0, 1)   # (6, n_valid)
    return x.mean(axis=1).tolist(), (x.std(axis=1) + 1e-6).tolist()


def normalise(img: np.ndarray, mean, std) -> np.ndarray:
    """uint16 (6, H, W) -> float32 standardised; no-data pixels become 0."""
    x = np.clip(img.astype(np.float32) / 10000.0, 0, 1)
    nodata = (img == 0).all(axis=0)
    x = (x - np.asarray(mean, np.float32)[:, None, None]) / np.asarray(std, np.float32)[:, None, None]
    x[:, nodata] = 0
    return x


class ChipDataset(Dataset):
    def __init__(self, imgs, lbls, mean, std, augment: bool = False):
        self.imgs, self.lbls = imgs, lbls
        self.mean, self.std, self.augment = mean, std, augment

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        x = normalise(self.imgs[i], self.mean, self.std)
        y = self.lbls[i].copy()
        y[(self.imgs[i] == 0).all(axis=0)] = IGNORE
        if self.augment:                                  # random flips and 90-degree turns
            k = np.random.randint(4)
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y).astype(np.int64))
