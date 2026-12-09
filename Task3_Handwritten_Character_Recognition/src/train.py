"""Train the character CNN on MNIST or EMNIST letters.

Example:
    python -m src.train --dataset mnist          --epochs 4 --out artifacts/cnn_mnist.pt
    python -m src.train --dataset emnist-letters --epochs 6 --out artifacts/cnn_emnist_letters.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from .data import NUM_CLASSES, build_loaders, class_names
from .models import HCRNet, count_parameters


def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / total


def train(args) -> dict:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, _ = build_loaders(
        args.dataset, root=args.data, batch_size=args.batch_size, num_workers=args.workers
    )
    model = HCRNet(NUM_CLASSES[args.dataset]).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader)
    )

    print(f"dataset={args.dataset} params={count_parameters(model):,} "
          f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} device={device}")

    history, best_acc = [], 0.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        started, running = time.time(), 0.0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimiser.step()
            scheduler.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={running / step:.4f}", flush=True)

        val_acc = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": round(running / len(train_loader), 4),
            "val_acc": round(val_acc, 4),
            "lr": round(optimiser.param_groups[0]["lr"], 6),
            "seconds": round(time.time() - started, 1),
        }
        history.append(row)
        print(f"epoch {epoch}: {row}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "dataset": args.dataset,
                    "num_classes": NUM_CLASSES[args.dataset],
                    "classes": class_names(args.dataset),
                    "val_acc": best_acc,
                    "epoch": epoch,
                },
                out_path,
            )
            print(f"  saved new best -> {out_path} ({best_acc:.4f})", flush=True)

    summary = {
        "dataset": args.dataset,
        "epochs": args.epochs,
        "best_val_acc": round(best_acc, 4),
        "params": count_parameters(model),
        "history": history,
        "checkpoint": str(out_path),
    }
    metrics_path = out_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2))
    print(f"done: best_val_acc={best_acc:.4f} -> {metrics_path}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Train the handwritten-character CNN")
    p.add_argument("--dataset", default="mnist", choices=["mnist", "emnist-letters"])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="artifacts/cnn_mnist.pt")
    p.add_argument("--seed", type=int, default=0)
    train(p.parse_args())


if __name__ == "__main__":
    main()
