"""Leave-lakes-out cross-validation of the U-Net (task V2, Violet).

Why: a single fixed split gives one score that depends on which lakes happened to be held
out. Rotating the held-out lakes shows how consistently the model works on lakes it has
never seen, lake by lake.

Design (the 3 test lakes Nakuru, Magadi and Ol Bolossat are NOT used here at all; they stay
untouched for the final test in src.model.evaluate):
    6 development lakes, 3 folds, 2 lakes held out per fold, paired so that each fold holds
    out one larger and one smaller lake:
        fold 1: hold out baringo + solai        train on naivasha, elementaita, turkana, bogoria
        fold 2: hold out naivasha + bogoria     train on baringo, elementaita, turkana, solai
        fold 3: hold out turkana + elementaita  train on baringo, naivasha, bogoria, solai
    Each fold trains for --epochs and scores its 2 held-out lakes after every epoch.

Outputs:
    outputs/results/cv_history.csv   fold, epoch, lake_id, iou, f1, precision, recall, area_err_pct
    outputs/results/cv_metrics.csv   per held-out lake at the chosen epoch: U-Net and both
                                     MNDWI baselines, plus mean and standard deviation
    outputs/results/cv_summary.json  chosen number of epochs for the final model
    outputs/figures/cv_curve.png     held-out IoU per lake against epoch
The chosen number of epochs is the one with the highest mean held-out IoU over the 6 lakes.
Pass it to src.model.train for the final model.

Run on a Colab GPU (~3 x 10-25 minutes; each fold resumes if Colab disconnects):
    python -m src.model.cv --chips-dir /content/chips --out-dir <Drive>/models/cv --epochs 30
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import FIGURES, IGNORE, RESULTS, mndwi
from src.model.metrics import confusion, mndwi_zero, otsu_threshold, scores

FOLDS = [["baringo", "solai"], ["naivasha", "bogoria"], ["turkana", "elementaita"]]


def baseline_rows(chips: dict) -> list[dict]:
    """MNDWI > 0 and per-lake Otsu scores for every development lake (no training needed)."""
    rows = []
    for lake, (imgs, lbls) in chips.items():
        t = otsu_threshold(imgs)
        for method, fn in (("mndwi_zero", mndwi_zero), ("mndwi_otsu", lambda im: mndwi(im) > t)):
            agg = np.zeros(4, int)
            for im, lb in zip(imgs, lbls):
                lb = lb.copy()
                lb[(im == 0).all(axis=0)] = IGNORE
                agg += np.array(confusion(fn(im), lb))
            rows.append({"lake_id": lake, "method": method, **scores(*agg)})
    return rows


def summarise(hist: pd.DataFrame, base: list[dict]):
    """Pick the epoch with the best mean held-out IoU; return (epoch, per-lake table)."""
    curve = hist.groupby("epoch").iou.mean()
    best = int(curve.idxmax())
    at = hist[hist.epoch == best][["fold", "lake_id", "iou", "f1", "precision", "recall", "area_err_pct"]]
    at = at.assign(method="unet")
    fold_of = {lk: i + 1 for i, f in enumerate(FOLDS) for lk in f}
    parts = [at]
    if base:
        parts.append(pd.DataFrame(base).assign(fold=lambda d: d.lake_id.map(fold_of)))
    table = pd.concat(parts, ignore_index=True)
    metrics = ["iou", "f1", "precision", "recall", "area_err_pct"]
    summary = table.groupby("method")[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    for method, r in summary.iterrows():
        table = pd.concat([table, pd.DataFrame([{"lake_id": "MEAN", "method": method,
                                                 **{m: r[f"{m}_mean"] for m in metrics}}]),
                           pd.DataFrame([{"lake_id": "STD", "method": method,
                                          **{m: r[f"{m}_std"] for m in metrics}}])], ignore_index=True)
    return best, curve, table


def curve_figure(hist: pd.DataFrame, best: int, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894", "#9b59b6", "#e84393", "#8c7a00"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    for c, (lake, g) in zip(colors, hist.groupby("lake_id")):
        ax.plot(g.epoch, g.iou, color=c, lw=1.6, label=lake)
    mean = hist.groupby("epoch").iou.mean()
    ax.plot(mean.index, mean.values, color="#191919", lw=2.4, label="mean")
    ax.axvline(best, color="#666666", ls=(0, (3, 3)), lw=1)
    ax.text(best + 0.3, 0.02, f"chosen: {best + 1} epochs", color="#666666", fontsize=8)
    ax.set_xlabel("epoch", color="#666666")
    ax.set_ylabel("IoU on held-out lake", color="#666666")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e6e6e6")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower right")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips-dir", required=True)
    ap.add_argument("--out-dir", required=True, help="folder for each fold's checkpoints, e.g. <Drive>/models/cv")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--encoder-weights", default="imagenet", help="'imagenet' or 'none' (testing only)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # imported here so the tests and --help work without PyTorch
    from src.model.data import load_lake_chips
    from src.model.train import fit

    lakes = [lk for f in FOLDS for lk in f]
    chips = load_lake_chips(args.chips_dir, lakes)
    print("chips per lake: " + ", ".join(f"{lk} {len(c[0])}" for lk, c in chips.items()))

    hist = []
    for k, held in enumerate(FOLDS, start=1):
        train_lakes = [lk for lk in lakes if lk not in held]
        print(f"\n=== fold {k}: hold out {' + '.join(held)}; train on {', '.join(train_lakes)} ===")
        x = np.concatenate([chips[lk][0] for lk in train_lakes])
        y = np.concatenate([chips[lk][1] for lk in train_lakes])
        _, _, _, h = fit(x, y, Path(args.out_dir) / f"fold{k}", args.epochs,
                         eval_sets={lk: chips[lk] for lk in held}, batch_size=args.batch_size, lr=args.lr,
                         workers=args.workers, encoder_weights=args.encoder_weights, seed=args.seed,
                         label=f"[fold {k}] ")
        hist += [{**r, "fold": k} for r in h]

    hist = pd.DataFrame(hist)
    best, curve, table = summarise(hist, baseline_rows(chips))
    RESULTS.mkdir(parents=True, exist_ok=True)
    hist.round(4).to_csv(RESULTS / "cv_history.csv", index=False)
    table.round(4).to_csv(RESULTS / "cv_metrics.csv", index=False)
    (RESULTS / "cv_summary.json").write_text(json.dumps(
        {"folds": FOLDS, "epochs_trained": args.epochs, "chosen_epochs": best + 1,
         "mean_heldout_iou_at_chosen": round(float(curve[best]), 4)}, indent=1))
    curve_figure(hist, best, FIGURES / "cv_curve.png")

    show = table.pivot_table(index="lake_id", columns="method", values="iou").round(3)
    print("\nHeld-out IoU per lake (U-Net at the chosen epoch vs baselines):")
    print(show.to_string())
    print(f"\nChosen number of epochs for the final model: {best + 1}")
    print(f"-> {RESULTS / 'cv_metrics.csv'}, cv_history.csv, cv_summary.json and {FIGURES / 'cv_curve.png'}")


if __name__ == "__main__":
    main()
