"""Evaluate the CRNN on held-out word lines and save a reading-comprehension figure.

Usage:
    python -m src.crnn_eval --checkpoint artifacts/crnn_words.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .crnn_train import evaluate
from .models import CRNN
from .words import VOCAB, WordLineDataset, collate, greedy_decode


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate the CRNN word recogniser")
    p.add_argument("--checkpoint", default="artifacts/crnn_words.pt")
    p.add_argument("--size", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--data", default="data")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = CRNN(ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Two held-out sets: unseen random letter strings (the harder test, because
    # no spelling can be guessed) and real English words from the vocabulary
    # slice never used while training.
    words = [w for w in VOCAB if 3 <= len(w) <= 6]
    val_words = ckpt.get("val_vocab") or words[int(len(words) * 0.8):]

    random_ds = WordLineDataset("val", args.data, size=args.size, seed=0, mode="random")
    words_ds = WordLineDataset("val", args.data, size=min(args.size, 600), seed=0,
                               vocab=val_words, mode="words")

    random_loader = DataLoader(random_ds, batch_size=args.batch_size, shuffle=False,
                               collate_fn=collate)
    words_loader = DataLoader(words_ds, batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate)

    device = torch.device("cpu")
    metrics = evaluate(model, random_loader, device)
    word_metrics = evaluate(model, words_loader, device)

    print(f"random strings: word accuracy {metrics['word_accuracy']:.2%} | "
          f"character error rate {metrics['char_error_rate']:.2%} on {metrics['n']} lines")
    print(f"real words:     word accuracy {word_metrics['word_accuracy']:.2%} | "
          f"character error rate {word_metrics['char_error_rate']:.2%} "
          f"on {word_metrics['n']} lines")
    print("random examples:", metrics["samples"][:6])
    print("word examples:  ", word_metrics["samples"][:6])

    out = Path(args.checkpoint)
    (out.with_suffix(".test.json")).write_text(json.dumps(
        {"random_strings": metrics, "real_words": word_metrics}, indent=2))

    # Figure: eight word lines annotated with the true and predicted reading
    n = 8
    fig, axes = plt.subplots(n, 1, figsize=(6.5, 1.15 * n))
    shown = 0
    with torch.no_grad():
        for images, targets, lengths in words_loader:
            texts = greedy_decode(model(images))
            offset = 0
            for i, (text, length) in enumerate(zip(texts, lengths.tolist())):
                truth = "".join(chr(96 + int(t)) for t in targets[offset: offset + length])
                offset += length
                if shown >= n:
                    break
                ax = axes[shown]
                ax.imshow(images[i, 0].numpy(), cmap="gray")
                ax.set_title(f"true: {truth}   read: {text}", fontsize=10,
                             color="green" if text == truth else "crimson")
                ax.axis("off")
                shown += 1
            if shown >= n:
                break
    fig.suptitle("CRNN reading handwritten word lines (CTC)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".words.png"), dpi=130)
    plt.close(fig)
    print("figure written to", out.with_suffix(".words.png"))


if __name__ == "__main__":
    main()
