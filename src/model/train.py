"""Train the U-Net water segmentation model (tasks V2 and V6, Violet).

Model: U-Net with a ResNet-34 encoder pretrained on ImageNet (segmentation-models-pytorch),
first layer adapted to our 6 Sentinel-2 bands. We do NOT build the network from scratch:
we fine-tune a pretrained one on our chips (transfer learning).

Settings: AdamW (learning rate 3e-4, weight decay 1e-4), cosine learning-rate schedule,
batch size 16, random flips and 90-degree rotations, seed 42.
Loss: Dice loss + binary cross-entropy, both ignoring pixels labelled 255.

How the model is trained (two steps):
  1. src.model.cv runs leave-lakes-out cross-validation on the 6 non-test lakes and picks the
     number of epochs that works best on lakes the model has not seen.
  2. This script then trains the FINAL model on all 6 lakes (Baringo, Naivasha, Elementaita,
     Turkana south basin, Bogoria, Solai) for that number of epochs. The 3 test lakes
     (Nakuru, Magadi, Ol Bolossat) are never touched until src.model.evaluate.

Saves to --out-dir:
    last.pth           after every epoch (training resumes from here if Colab disconnects)
    final_model.pth    the finished model (use this one for evaluate and predict)
    history.csv        training loss per epoch

Run on a Colab GPU (Runtime -> Change runtime type -> T4 GPU):
    python -m src.model.train --chips-dir /content/chips --out-dir <Drive>/models --epochs <from cv>
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.common import IGNORE, S2_BANDS
from src.model.data import ChipDataset, band_stats, load_lake_chips
from src.model.metrics import scores

DEV_LAKES = ["baringo", "naivasha", "elementaita", "turkana", "bogoria", "solai"]   # never the test lakes


def build_model(encoder_weights="imagenet"):
    return smp.Unet(encoder_name="resnet34", encoder_weights=encoder_weights,
                    in_channels=len(S2_BANDS), classes=1)


class DiceBCELoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True, ignore_index=IGNORE)

    def forward(self, logits, target):
        known = target != IGNORE
        bce = F.binary_cross_entropy_with_logits(logits[:, 0][known], target[known].float()) if known.any() \
            else logits.sum() * 0
        return self.dice(logits, target) + bce


def set_seed(seed: int):
    random.seed(seed)                      # same seed -> same shuffling and augmentation order
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate_loader(model, loader, device):
    """IoU, F1, precision, recall and area error over every known pixel in a loader."""
    model.eval()
    tp = fp = fn = tn = 0
    for x, y in loader:
        pred = (model(x.to(device))[:, 0] > 0).cpu().numpy()
        y = y.numpy()
        known = y != IGNORE
        t = y == 1
        tp += int((pred & t & known).sum())
        fp += int((pred & ~t & known).sum())
        fn += int((~pred & t & known).sum())
        tn += int((~pred & ~t & known).sum())
    return scores(tp, fp, fn, tn)


def fit(train_x, train_y, out_dir, epochs, eval_sets=None, batch_size=16, lr=3e-4, workers=2,
        encoder_weights="imagenet", seed=42, device=None, label=""):
    """Train a U-Net on (train_x, train_y) for a fixed number of epochs.

    eval_sets: optional {lake_id: (x, y)} scored after every epoch (used by cross-validation).
    Checkpoints to out_dir/last.pth after every epoch and resumes from it if it exists.
    Returns (model, mean, std, history) where history has one row per epoch (and per lake).
    """
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pth"
    state = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    mean, std = (state["mean"], state["std"]) if state else band_stats(train_x)

    gen = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(ChipDataset(train_x, train_y, mean, std, augment=True), batch_size=batch_size,
                          shuffle=True, num_workers=workers, generator=gen,
                          drop_last=len(train_x) > batch_size)
    eval_dls = {lk: DataLoader(ChipDataset(x, y, mean, std), batch_size=batch_size, num_workers=workers)
                for lk, (x, y) in (eval_sets or {}).items()}

    weights = None if (state or str(encoder_weights).lower() == "none") else encoder_weights
    model = build_model(weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = DiceBCELoss()
    start, history = 0, []
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start, history = state["epoch"] + 1, state["history"]
        print(f"{label}resuming from epoch {start}")

    for epoch in range(start, epochs):
        model.train()
        t0, losses = time.time(), []
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "seconds": round(time.time() - t0)}
        msg = f"{label}epoch {epoch:3d}  loss {row['train_loss']:.4f}"
        if eval_dls:
            for lk, dl in eval_dls.items():
                s = evaluate_loader(model, dl, device)
                history.append({**row, "lake_id": lk, **s})
                msg += f"  {lk} IoU {s['iou']:.3f}"
        else:
            history.append(row)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "history": history, "mean": mean, "std": std, "bands": S2_BANDS}, last)
        print(msg + f"  ({row['seconds']} s)")
    return model, mean, std, history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, required=True, help="number of epochs chosen by src.model.cv")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--encoder-weights", default="imagenet", help="'imagenet' or 'none' (testing only)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("WARNING: no GPU found. In Colab use Runtime -> Change runtime type -> T4 GPU.")
    chips = load_lake_chips(args.chips_dir, DEV_LAKES)
    x = np.concatenate([c[0] for c in chips.values()])
    y = np.concatenate([c[1] for c in chips.values()])
    print("final model trains on: " + ", ".join(f"{lk} ({len(c[0])})" for lk, c in chips.items())
          + f" = {len(x)} chips")

    out = Path(args.out_dir)
    model, mean, std, history = fit(x, y, out, args.epochs, batch_size=args.batch_size, lr=args.lr,
                                    workers=args.workers, encoder_weights=args.encoder_weights, seed=args.seed)
    torch.save({"model": model.state_dict(), "mean": mean, "std": std, "epochs": args.epochs,
                "trained_on": list(chips), "bands": S2_BANDS}, out / "final_model.pth")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    print(f"done -> {out / 'final_model.pth'}")


if __name__ == "__main__":
    main()
