"""Score the trained U-Net against the two baselines on lakes it never saw (tasks V3-V4, Violet).

Test sets:
    test       every valid chip from the test lakes (Nakuru, Magadi, Ol Bolossat), JRC labels
    test_hand  the 40 hand-corrected chips (most trustworthy), if built
Methods: unet, mndwi_zero (MNDWI > 0), mndwi_otsu (MNDWI > one Otsu threshold per lake, set
from all of that lake's chips together; Otsu fails on chips that are all land or all water)

Outputs:
    outputs/results/model_metrics.csv   dataset, method, lake_id ("all" = pooled), iou, f1,
                                        precision, recall, area_err_pct, n_chips
    outputs/figures/model_examples.png  six test chips: image, label, U-Net, MNDWI > 0

Run (GPU optional, a few minutes):
    python -m src.model.evaluate --chips-dir /content/chips --model /content/drive/MyDrive/kenya-lakes/models/final_model.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common import FIGURES, IGNORE, RESULTS
from src.model.data import load_split, normalise
from src.common import mndwi
from src.model.metrics import confusion, mndwi_zero, otsu_threshold, scores
from src.model.train import build_model


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(encoder_weights=None)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["mean"], ck["std"]


@torch.no_grad()
def unet_predict(model, imgs, mean, std, device, batch=16):
    out = []
    for i in range(0, len(imgs), batch):
        x = torch.from_numpy(np.stack([normalise(im, mean, std) for im in imgs[i:i + batch]])).to(device)
        out.append((model(x)[:, 0] > 0).cpu().numpy())
    return np.concatenate(out)


def score_set(name, imgs, lbls, lake_ids, unet_preds):
    lake_ids = np.asarray(lake_ids)
    thresholds = {lk: otsu_threshold(imgs[lake_ids == lk]) for lk in np.unique(lake_ids)}
    methods = {"unet": lambda i: unet_preds[i], "mndwi_zero": lambda i: mndwi_zero(imgs[i]),
               "mndwi_otsu": lambda i: mndwi(imgs[i]) > thresholds[lake_ids[i]]}
    rows = []
    for method, fn in methods.items():
        per_lake = {}
        for i in range(len(imgs)):
            lbl = lbls[i].copy()
            lbl[(imgs[i] == 0).all(axis=0)] = IGNORE
            c = confusion(fn(i), lbl)
            agg = per_lake.setdefault(lake_ids[i], [0, 0, 0, 0, 0])
            for k in range(4):
                agg[k] += c[k]
            agg[4] += 1
        total = np.sum(list(per_lake.values()), axis=0)
        for lake, agg in list(per_lake.items()) + [("all", total)]:
            rows.append({"dataset": name, "method": method, "lake_id": lake, **scores(*agg[:4]), "n_chips": int(agg[4])})
    return rows


def example_figure(imgs, lbls, preds, out_path, n=6):
    import matplotlib.pyplot as plt

    from src.dataset.hand_label import rgb

    idx = np.linspace(0, len(imgs) - 1, min(n, len(imgs))).astype(int)
    fig, axes = plt.subplots(len(idx), 4, figsize=(10, 2.6 * len(idx)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idx):
        lbl = np.where(lbls[i] == IGNORE, np.nan, lbls[i])
        for c, (title, arr, cmap) in enumerate([("Image", rgb(imgs[i]), None), ("Label", lbl, "Blues"),
                                                ("U-Net", preds[i], "Blues"), ("MNDWI > 0", mndwi_zero(imgs[i]), "Blues")]):
            axes[r, c].imshow(arr, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
            axes[r, c].set_axis_off()
            if r == 0:
                axes[r, c].set_title(title)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", default=None, help="manifest.csv (default: <chips-dir>/manifest.csv)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, mean, std = load_model(args.model, device)
    chips = Path(args.chips_dir)
    man = pd.read_csv(args.manifest or chips / "manifest.csv")

    rows = []
    imgs, lbls = load_split(chips, "test")
    test_man = man[man.split == "test"].sort_values(["file", "index"])   # same order as load_split
    lake_ids = test_man.lake_id.to_numpy()
    if len(lake_ids) != len(imgs):
        raise SystemExit("manifest does not match the test chips; rebuild chips or pass --manifest")
    preds = unet_predict(model, imgs, mean, std, device)
    rows += score_set("test", imgs, lbls, lake_ids, preds)
    example_figure(imgs, lbls, preds, FIGURES / "model_examples.png")

    hand = chips / "test_hand" / "test_hand.npz"
    if hand.exists():
        with np.load(hand) as z:
            h_imgs, h_lbls, h_lakes = z["img"], z["lbl"], z["lake_id"]
        rows += score_set("test_hand", h_imgs, h_lbls, h_lakes, unet_predict(model, h_imgs, mean, std, device))
    else:
        print("no hand-corrected set yet (chips/test_hand/test_hand.npz); scoring JRC test labels only")

    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(RESULTS / "model_metrics.csv", index=False)
    print(df[df.lake_id == "all"].round(3).to_string(index=False))
    print(f"\n-> {RESULTS / 'model_metrics.csv'} and {FIGURES / 'model_examples.png'}")


if __name__ == "__main__":
    main()
