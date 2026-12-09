"""Dataset loading for handwritten character recognition.

Two datasets are supported:
  * ``mnist``          - 10 handwritten digits (0-9), 60k train / 10k test
  * ``emnist-letters`` - 26 handwritten letters (upper and lower case merged),
                         124,800 train / 20,800 test

Everything is grayscale 28x28, normalised with the training-split statistics of
the chosen dataset.
"""

from __future__ import annotations

import torch
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Subset

# torchvision's default MNIST mirror host is dead; use the S3 mirror instead.
torchvision.datasets.MNIST.mirrors = ["https://ossci-datasets.s3.amazonaws.com/mnist/"]

# (mean, std) of the training split, per dataset.
STATS = {
    "mnist": ((0.1307,), (0.3081,)),
    "emnist-letters": ((0.1736,), (0.3317,)),
}

# EMNIST 'letters' is the case-merged split: 26 classes, labels 1..26 = a..z.
NUM_CLASSES = {"mnist": 10, "emnist-letters": 26}

EMNIST_LETTER_CLASSES = [chr(c) for c in range(97, 123)]


def class_names(dataset: str) -> list[str]:
    if dataset == "mnist":
        return [str(d) for d in range(10)]
    if dataset == "emnist-letters":
        return EMNIST_LETTER_CLASSES
    raise ValueError(f"unknown dataset: {dataset}")


def upright(img: Image.Image) -> Image.Image:
    """EMNIST stores images transposed relative to MNIST; undo the transposition.

    Stored sideways + mirrored, so one transpose across the diagonal restores
    upright letters (verified against known A/B/C samples).
    """
    return img.transpose(Image.TRANSPOSE)


class Upright:
    """PIL transform wrapper applying :func:`upright` when enabled."""

    def __init__(self, enabled: bool):
        self.enabled = enabled

    def __call__(self, img):
        return upright(img) if self.enabled else img


def build_transform(dataset: str, train: bool) -> T.Compose:
    mean, std = STATS[dataset]
    ops = [Upright(dataset == "emnist-letters")]
    if train:
        # Small affine jitter: the classic handwriting-augmentation baseline.
        ops.append(T.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.94, 1.06)))
    ops += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(ops)


def _raw(dataset: str, root: str, train: bool):
    """Raw (un-normalised, PIL) dataset."""
    if dataset == "mnist":
        return torchvision.datasets.MNIST(root=root, train=train, download=True)
    if dataset == "emnist-letters":
        return torchvision.datasets.EMNIST(root=root, split="letters", train=train, download=True)
    raise ValueError(f"unknown dataset: {dataset!r} (use 'mnist' or 'emnist-letters')")


class Transformed:
    """Applies a transform to a (PIL) base dataset and shifts EMNIST labels to 0..46."""

    def __init__(self, base, transform: T.Compose, label_offset: int):
        self.base, self.transform, self.label_offset = base, transform, label_offset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        img, label = self.base[index]
        return self.transform(img), label - self.label_offset


def build_datasets(dataset: str, root: str = "data", val_split: float = 0.1, seed: int = 0):
    """Return ``(train, val, test)`` datasets; train is augmented, val/test are not."""
    offset = 1 if dataset == "emnist-letters" else 0
    train_full = _raw(dataset, root, train=True)
    test_raw = _raw(dataset, root, train=False)

    n_total = len(train_full)
    n_val = int(n_total * val_split)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=generator).tolist()

    train_base = Transformed(train_full, build_transform(dataset, True), offset)
    val_base = Transformed(train_full, build_transform(dataset, False), offset)

    return (
        Subset(train_base, perm[n_val:]),
        Subset(val_base, perm[:n_val]),
        Transformed(test_raw, build_transform(dataset, False), offset),
    )


def build_loaders(
    dataset: str,
    root: str = "data",
    batch_size: int = 128,
    num_workers: int = 2,
    val_split: float = 0.1,
):
    train_ds, val_ds, test_ds = build_datasets(dataset, root, val_split)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=num_workers),
        DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=num_workers),
    )


if __name__ == "__main__":
    xb, yb = next(iter(build_loaders("mnist", batch_size=8)[0]))
    print("mnist batch:", tuple(xb.shape), yb.tolist())
    xb, yb = next(iter(build_loaders("emnist-letters", batch_size=8)[0]))
    print("emnist batch:", tuple(xb.shape), yb.tolist())
    print("emnist classes:", "".join(class_names("emnist-letters")))
