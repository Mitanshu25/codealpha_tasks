"""Evaluate a trained character CNN on the official test split.

Produces:
  * ``artifacts/<name>.metrics.json``  - accuracy, per-class precision/recall/F1
  * ``artifacts/<name>.confusion.png`` - confusion matrix
  * ``artifacts/<name>.samples.png``   - sample predictions (green = correct, red = wrong)

Usage:
    python -m src.evaluate --checkpoint artifacts/cnn_mnist.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

from .data import NUM_CLASSES, build_loaders
from .models import HCRNet


def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    m = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def per_class_report(m: np.ndarray, classes: list[str]) -> dict:
    report = {}
    for i, name in enumerate(classes):
        tp = m[i, i]
        support = m[i].sum()
        predicted = m[:, i].sum()
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[name] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "support": int(support),
        }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a character CNN checkpoint")
    p.add_argument("--checkpoint", default="artifacts/cnn_mnist.pt")
    p.add_argument("--data", default="data")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    dataset, classes = ckpt["dataset"], ckpt["classes"]

    model = HCRNet(ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _, _, test_loader = build_loaders(dataset, root=args.data,
                                      batch_size=args.batch_size, num_workers=args.workers)

    y_true: list[int] = []
    y_pred: list[int] = []
    probs: list[np.ndarray] = []
    images: list[np.ndarray] = []

    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x)
            p_y = logits.softmax(1)
            y_true += y.tolist()
            y_pred += logits.argmax(1).tolist()
            probs.append(p_y.numpy())
            images.append(x.numpy())

    y_true_a = np.array(y_true)
    y_pred_a = np.array(y_pred)
    prob_a = np.concatenate(probs)
    img_a = np.concatenate(images)
    acc = float((y_true_a == y_pred_a).mean())
    m = confusion(y_true_a, y_pred_a, len(classes))

    out = Path(args.checkpoint)
    metrics = {
        "dataset": dataset,
        "checkpoint": str(out),
        "test_size": int(len(y_true_a)),
        "test_accuracy": round(acc, 4),
        "test_error_rate": round(1 - acc, 4),
        "mean_confidence": round(float(prob_a.max(1).mean()), 4),
        "per_class": per_class_report(m, classes),
        "confusion_matrix": m.tolist(),
    }
    metrics_path = out.with_suffix(".test.json")
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"{dataset}: test accuracy {acc:.4f} on {len(y_true_a)} images -> {metrics_path}")

    # Confusion matrix figure
    fig, ax = plt.subplots(figsize=(10, 9) if len(classes) > 12 else (7, 6))
    # Log colour scale: at 99 % accuracy the errors would be invisible linearly.
    im = ax.imshow(m + 1, cmap="Blues", norm=LogNorm(vmin=1, vmax=max(m.max(), 2)))
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{dataset} confusion matrix (test acc {acc:.2%})")
    ax.set_xticks(range(len(classes)), classes, fontsize=7 if len(classes) > 12 else 10)
    ax.set_yticks(range(len(classes)), classes, fontsize=7 if len(classes) > 12 else 10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".confusion.png"), dpi=140)
    plt.close(fig)

    # Sample predictions figure: half correct, half misclassified, so the
    # figure shows exactly where the model fails rather than only its successes.
    n = 24
    rng = np.random.default_rng(0)
    hits = np.where(y_true_a == y_pred_a)[0]
    misses = np.where(y_true_a != y_pred_a)[0]
    idx = np.concatenate([
        rng.choice(hits, size=n // 2, replace=False),
        rng.choice(misses, size=n // 2, replace=len(misses) < n // 2),
    ])
    rng.shuffle(idx)
    fig, axes = plt.subplots(4, 6, figsize=(9, 6.4))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(img_a[i].squeeze(), cmap="gray")
        ok = y_true_a[i] == y_pred_a[i]
        ax.set_title(f"true {classes[y_true_a[i]]} / pred {classes[y_pred_a[i]]}",
                     fontsize=8, color="green" if ok else "crimson")
        ax.axis("off")
    fig.suptitle(f"sample predictions - {dataset} (test acc {acc:.2%}; "
                 f"green = correct, red = wrong)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".samples.png"), dpi=140)
    plt.close(fig)
    print("figures written next to the checkpoint")


if __name__ == "__main__":
    main()
