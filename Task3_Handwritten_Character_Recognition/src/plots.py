"""Plot training curves from the JSON metrics written by the trainers.

Usage:
    python -m src.plots
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARTIFACTS = Path("artifacts")


def load(name: str) -> dict | None:
    path = ARTIFACTS / name
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for label, fname, colour in [
        ("MNIST digits", "cnn_mnist.metrics.json", "tab:blue"),
        ("EMNIST letters", "cnn_emnist_letters.metrics.json", "tab:green"),
    ]:
        data = load(fname)
        if not data:
            continue
        epochs = [h["epoch"] for h in data["history"]]
        axes[0].plot(epochs, [h["train_loss"] for h in data["history"]],
                     marker="o", label=label, color=colour)
        axes[1].plot(epochs, [h["val_acc"] * 100 for h in data["history"]],
                     marker="o", label=label, color=colour)

    axes[0].set_title("character CNN - training loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[1].set_title("character CNN - validation accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy (%)")
    axes[1].set_ylim(80, 100)

    crnn = load("crnn_words.metrics.json")
    if crnn:
        epochs = [h["epoch"] for h in crnn["history"]]
        axes[2].plot(epochs, [h["train_loss"] for h in crnn["history"]],
                     marker="o", color="tab:purple", label="CTC loss")
        axes[2].set_xlabel("epoch")
        axes[2].set_ylabel("CTC loss")
        axes[2].set_title("CRNN - CTC training loss")
        twin = axes[2].twinx()
        twin.plot(epochs, [h["val_cer"] * 100 for h in crnn["history"]],
                  marker="s", color="tab:red", label="validation CER (%)")
        twin.set_ylabel("character error rate (%)")
        lines = axes[2].get_lines() + twin.get_lines()
        axes[2].legend(lines, [l.get_label() for l in lines], loc="best")

    for ax in axes:
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.tight_layout()
    out = ARTIFACTS / "training_curves.png"
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
