"""Scores for water maps and the two non-ML baselines (task V1). No PyTorch needed.

All functions take a predicted water mask (bool) and a label (0 land, 1 water, 255 ignore).
Pixels labelled 255 are left out of every score.
"""
from __future__ import annotations

import numpy as np
from skimage.filters import threshold_otsu

from src.common import IGNORE, mndwi


def confusion(pred: np.ndarray, lbl: np.ndarray):
    """Return (tp, fp, fn, tn) counts over known pixels."""
    known = lbl != IGNORE
    p = pred.astype(bool)[known]
    t = (lbl[known] == 1)
    return (int(np.sum(p & t)), int(np.sum(p & ~t)), int(np.sum(~p & t)), int(np.sum(~p & ~t)))


def scores(tp: int, fp: int, fn: int, tn: int = 0) -> dict:
    """IoU, F1, precision, recall and area error (% difference in water pixel count)."""
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    rec = tp / (tp + fn) if (tp + fn) else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    true_water = tp + fn
    area_err = 100 * ((tp + fp) - true_water) / true_water if true_water else np.nan
    return {"iou": iou, "f1": f1, "precision": prec, "recall": rec, "area_err_pct": area_err}


def mndwi_zero(img: np.ndarray) -> np.ndarray:
    """Baseline 1: water where MNDWI > 0 (Xu, 2006)."""
    return mndwi(img) > 0


def otsu_threshold(imgs) -> float:
    """One Otsu threshold on MNDWI for a whole lake (all its chips or its full composite).

    Otsu needs both land and water in the histogram; a single chip that is all water or all
    land gives a meaningless threshold, so the evaluation pools each lake's chips first.
    """
    vals = []
    for img in imgs:
        valid = ~(img == 0).all(axis=0)
        vals.append(mndwi(img)[valid][::7])          # every 7th pixel is plenty for a histogram
    vals = np.concatenate(vals) if vals else np.array([])
    if vals.size < 10 or vals.min() == vals.max():
        return 0.0
    return float(threshold_otsu(vals))


def mndwi_otsu(img: np.ndarray) -> np.ndarray:
    """Baseline 2: water where MNDWI > a threshold chosen for this chip by Otsu's method."""
    m = mndwi(img)
    valid = ~(img == 0).all(axis=0)
    vals = m[valid]
    if vals.size < 10 or vals.min() == vals.max():
        return m > 0
    return m > threshold_otsu(vals)
