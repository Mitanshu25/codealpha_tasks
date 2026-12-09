"""Classify one or more handwritten character images from disk.

The preprocessing follows the MNIST/EMNIST convention: grayscale -> auto-invert
(handwriting is white on black) -> crop to the ink -> scale the glyph to 20x20
-> paste in a 28x28 frame centred on the glyph's centre of mass.

Usage:
    python -m src.predict --checkpoint artifacts/cnn_mnist.pt path/to/digit.png
    python -m src.predict --checkpoint artifacts/cnn_emnist_letters.pt --top 3 samples/*.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import STATS
from .models import HCRNet


def preprocess(image: Image.Image, dataset: str, size: int = 28) -> torch.Tensor:
    """Turn any handwriting picture into the 28x28 tensor the model expects."""
    img = image.convert("L")
    arr = np.asarray(img, dtype=np.float32)

    # Ink should be bright: invert if the image is mostly bright (dark ink on paper)
    if arr.mean() > 127:
        arr = 255.0 - arr

    # Crop to the ink, keeping a small margin
    mask = arr > 40
    if mask.any():
        rows, cols = np.where(mask)
        arr = arr[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1]

    # Scale so that the longer side is 20 px, as in the MNIST construction
    h, w = arr.shape
    scale = 20.0 / max(h, w)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    arr = np.asarray(Image.fromarray(arr).resize(new_size, Image.LANCZOS), dtype=np.float32)

    # Paste into a 28x28 black canvas, centred on the centre of mass
    canvas = np.zeros((size, size), dtype=np.float32)
    weight = arr.sum()
    if weight > 0:
        ys, xs = np.indices(arr.shape)
        cy = int(round((ys * arr).sum() / weight))
        cx = int(round((xs * arr).sum() / weight))
    else:
        cy, cx = arr.shape[0] // 2, arr.shape[1] // 2
    top = min(max(size // 2 - cy, 0), size - arr.shape[0])
    left = min(max(size // 2 - cx, 0), size - arr.shape[1])
    canvas[top: top + arr.shape[0], left: left + arr.shape[1]] = arr

    mean, std = STATS[dataset]
    tensor = torch.from_numpy(canvas / 255.0).unsqueeze(0)
    return (tensor - mean[0]) / std[0]


def load_model(checkpoint: str | Path) -> tuple[HCRNet, dict]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = HCRNet(ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(model: HCRNet, batch: torch.Tensor, classes: list[str], top: int = 1):
    probs = model(batch).softmax(1)[0]
    conf, idx = probs.topk(top)
    return [(classes[i], round(float(c), 4)) for c, i in zip(conf, idx)]


def main() -> None:
    p = argparse.ArgumentParser(description="Predict handwritten characters from images")
    p.add_argument("images", nargs="+", help="image files to classify")
    p.add_argument("--checkpoint", default="artifacts/cnn_mnist.pt")
    p.add_argument("--top", type=int, default=1, help="show the n most likely classes")
    args = p.parse_args()

    model, ckpt = load_model(args.checkpoint)
    batch = torch.stack([preprocess(Image.open(f), ckpt["dataset"]) for f in args.images])
    for path in args.images:
        result = predict(model, batch[args.images.index(path)].unsqueeze(0), ckpt["classes"], args.top)
        print(f"{path}: " + ", ".join(f"{cls} ({conf:.2%})" for cls, conf in result))


if __name__ == "__main__":
    main()
