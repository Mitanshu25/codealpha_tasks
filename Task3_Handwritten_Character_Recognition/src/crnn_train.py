"""Train the CRNN to read whole word lines with CTC.

The word images are composed from real EMNIST handwriting (see ``src/words.py``),
so this trains a genuine image-to-sequence model without an extra dataset.

Usage:
    python -m src.crnn_train --epochs 8 --train-size 9000 --val-size 1200 \
        --out artifacts/crnn_words.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .models import CRNN, count_parameters
from .words import VOCAB, WordLineDataset, collate, greedy_decode


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate(model: CRNN, loader, device) -> dict:
    model.eval()
    exact = total = edits = chars = 0
    samples: list[tuple[str, str]] = []
    with torch.no_grad():
        for images, targets, target_lengths in loader:
            images = images.to(device)
            log_probs = model(images)
            texts = greedy_decode(log_probs.cpu())
            offset = 0
            for text, length in zip(texts, target_lengths.tolist()):
                truth = "".join(chr(96 + int(t)) for t in targets[offset: offset + length])
                offset += length
                total += 1
                edits += levenshtein(text, truth)
                chars += len(truth)
                exact += int(text == truth)
                if len(samples) < 12:
                    samples.append((truth, text))
    return {
        "word_accuracy": round(exact / max(total, 1), 4),
        "char_error_rate": round(edits / max(chars, 1), 4),
        "samples": samples,
        "n": total,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train the CRNN word recogniser")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--train-size", type=int, default=9000)
    p.add_argument("--val-size", type=int, default=1200)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="artifacts/crnn_words.pt")
    p.add_argument("--init", default=None,
                   help="checkpoint to warm-start from (fine-tuning / warm restart)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    words = [w for w in VOCAB if 3 <= len(w) <= 6]

    # Training on random letter strings: every slot is a new string, so the model
    # cannot memorise a vocabulary and must genuinely read each glyph.
    train_ds = WordLineDataset("train", args.data, size=args.train_size,
                               seed=args.seed, mode="random")
    val_ds = WordLineDataset("val", args.data, size=args.val_size,
                             seed=args.seed, mode="random")
    # A second, harder check: real words the model has never composed before.
    words_ds = WordLineDataset("val", args.data, size=600, seed=args.seed,
                               vocab=words, mode="words")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=args.workers)
    words_loader = DataLoader(words_ds, batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate, num_workers=args.workers)

    model = CRNN(num_classes=26).to(device)
    if args.init:
        state = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        print(f"warm-started from {args.init} (epoch {state.get('epoch')}, "
              f"val CER {state.get('val_cer')})")
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader))

    print(f"params={count_parameters(model):,} train_lines={len(train_ds)} "
          f"val_lines={len(val_ds)} real_word_check={len(words_ds)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best_cer = 1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        started, running = time.time(), 0.0
        for step, (images, targets, target_lengths) in enumerate(train_loader, 1):
            images, targets = images.to(device), targets.to(device)
            log_probs = model(images)
            input_lengths = torch.full((images.shape[0],), log_probs.shape[0], dtype=torch.long)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            scheduler.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={running / step:.4f}", flush=True)

        metrics = evaluate(model, val_loader, device)
        word_metrics = evaluate(model, words_loader, device)
        row = {"epoch": epoch, "train_loss": round(running / len(train_loader), 4),
               "val_word_acc": metrics["word_accuracy"], "val_cer": metrics["char_error_rate"],
               "real_word_acc": word_metrics["word_accuracy"],
               "real_word_cer": word_metrics["char_error_rate"],
               "seconds": round(time.time() - started, 1)}
        history.append(row)
        print(f"epoch {epoch}: {row}", flush=True)
        print("  random-string samples:", metrics["samples"][:4], flush=True)
        print("  real-word samples:   ", word_metrics["samples"][:4], flush=True)

        if metrics["char_error_rate"] <= best_cer:
            best_cer = metrics["char_error_rate"]
            torch.save({"state_dict": model.state_dict(), "num_classes": 26,
                        "alphabet": "abcdefghijklmnopqrstuvwxyz",
                        "val_cer": best_cer, "epoch": epoch}, out)
            print(f"  saved new best -> {out} (CER {best_cer:.4f})", flush=True)

    summary = {"epochs": args.epochs, "best_val_cer": best_cer, "history": history,
               "params": count_parameters(model), "checkpoint": str(out)}
    (out.with_suffix(".metrics.json")).write_text(json.dumps(summary, indent=2))
    print(f"done: best validation CER {best_cer:.2%}")


if __name__ == "__main__":
    main()
