"""Train the U-Net water segmentation model (task V2, Violet).

Model: U-Net with a ResNet-34 encoder pretrained on ImageNet (segmentation-models-pytorch),
first layer adapted to our 6 Sentinel-2 bands. We do NOT build the network from scratch:
we fine-tune a pretrained one on our chips (transfer learning).

Loss: Dice loss + binary cross-entropy, both ignoring pixels labelled 255.
Each epoch: train on the train lakes, score IoU on the validation lakes (Bogoria, Solai).
Saves to --out-dir:
    last.pth     after every epoch (training resumes from here if Colab disconnects)
    best.pth     the epoch with the highest validation IoU (use this one)
    history.csv  loss and validation scores per epoch

Run on a Colab GPU (Runtime -> Change runtime type -> T4 GPU), ~30-60 minutes:
    python -m src.model.train --chips-dir /content/chips --out-dir /content/drive/MyDrive/kenya-lakes/models
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.common import IGNORE, S2_BANDS
from src.model.data import ChipDataset, band_stats, load_split
from src.model.metrics import scores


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


@torch.no_grad()
def evaluate_loader(model, loader, device):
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--encoder-weights", default="imagenet", help="'imagenet' or 'none' (testing only)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found. In Colab use Runtime -> Change runtime type -> T4 GPU.")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tr_x, tr_y = load_split(args.chips_dir, "train")
    va_x, va_y = load_split(args.chips_dir, "val")
    print(f"train chips: {len(tr_x)}   val chips: {len(va_x)}")

    last = out / "last.pth"
    state = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    mean, std = (state["mean"], state["std"]) if state else band_stats(tr_x)

    train_dl = DataLoader(ChipDataset(tr_x, tr_y, mean, std, augment=True), batch_size=args.batch_size,
                          shuffle=True, num_workers=args.workers, drop_last=len(tr_x) > args.batch_size)
    val_dl = DataLoader(ChipDataset(va_x, va_y, mean, std), batch_size=args.batch_size, num_workers=args.workers)

    weights = None if args.encoder_weights.lower() == "none" else args.encoder_weights
    model = build_model(None if state else weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = DiceBCELoss()
    start, best_iou, history = 0, -1.0, []
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start, best_iou, history = state["epoch"] + 1, state["best_iou"], state["history"]
        print(f"resuming from epoch {start} (best val IoU so far {best_iou:.3f})")

    for epoch in range(start, args.epochs):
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
        val = evaluate_loader(model, val_dl, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val.items()},
               "seconds": round(time.time() - t0)}
        history.append(row)
        is_best = val["iou"] > best_iou
        best_iou = max(best_iou, val["iou"])
        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "epoch": epoch, "best_iou": best_iou, "history": history, "mean": mean, "std": std,
                "bands": S2_BANDS}
        torch.save(ckpt, last)
        if is_best:
            torch.save({"model": model.state_dict(), "mean": mean, "std": std, "epoch": epoch,
                        "val": val, "bands": S2_BANDS}, out / "best.pth")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  val IoU {val['iou']:.3f}  F1 {val['f1']:.3f}"
              f"  area err {val['area_err_pct']:+.1f}%  {'* best' if is_best else ''}  ({row['seconds']} s)")
    print(f"done. best val IoU {best_iou:.3f} -> {out / 'best.pth'}")


if __name__ == "__main__":
    main()
