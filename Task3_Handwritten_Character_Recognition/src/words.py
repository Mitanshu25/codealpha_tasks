"""Synthetic word-line dataset built from EMNIST letters.

This is the bridge between the character CNN and a CRNN: real handwritten
glyphs are composed into word images ("word lines"), so sequence-model
training can be demonstrated without licensing an extra dataset such as IAM.

Use a real word-line dataset (IAM, CVL, or your own scans) by swapping
:class:`WordLineDataset` for one whose ``__getitem__`` returns the same
``(image, label_indices)`` pair and pointing ``crnn_train.py`` at it.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .data import STATS, upright

ALPHABET = "abcdefghijklmnopqrstuvwxyz"

# A compact vocabulary of short, common words: enough to learn the task, small
# enough to train a CRNN from scratch on a CPU.
VOCAB = (
    "the and for you cat dog sun hat map pen cup box key run sit top bed red blue "
    "five gold hand idea jump kind lake moon nine open play quiz rain star tree "
    "unit vast wave yard zero apple bread chair dream early field grape house "
    "image juice knife lemon music night ocean paper queen river stone table "
    "under voice water young zebra plant smile train learn write music light "
    "small great happy quick green white black brown sound world heart"
).split()

IMAGE_HEIGHT = 32
GLYPH_SIZE = 20
MAX_LEN = 6


class WordLineDataset(Dataset):
    """Renders word lines as 1x32xW images with one label index per character.

    ``mode='random'`` draws a fresh random letter string for every slot, so the
    model cannot memorise a fixed vocabulary and has to read the glyphs.
    ``mode='words'`` composes real English words (used for the demo).
    """

    def __init__(self, split: str = "train", root: str = "data", size: int = 12000,
                 seed: int = 0, glyphs_per_letter: int = 300, vocab: list[str] | None = None,
                 mode: str = "random"):
        from .data import _raw  # local import keeps this module dependency-light

        self.seed = seed + (0 if split == "train" else 10_000)
        self.mode = mode
        self.offset = 0  # bumped each epoch for fresh glyph/spacing samples
        self.size = size

        emnist = _raw("emnist-letters", root, train=(split == "train"))
        # Bucket glyphs by lower-cased letter: 0..25 for a..z
        buckets: dict[int, list[np.ndarray]] = {i: [] for i in range(26)}
        for img, label in emnist:
            letter = label - 1
            idx = letter % 26  # 0..25 = A..Z, 26..51 = a..z
            if len(buckets[idx]) < glyphs_per_letter:
                buckets[idx].append(np.asarray(upright(img), dtype=np.float32) / 255.0)
            if all(len(v) >= glyphs_per_letter for v in buckets.values()):
                break
        self.glyphs = {k: np.stack(v) for k, v in buckets.items()}

        # Words are drawn from the vocabulary, trimmed to MAX_LEN characters
        self.words = vocab or [w for w in VOCAB if 3 <= len(w) <= MAX_LEN]

    def __len__(self) -> int:
        return self.size

    def set_epoch(self, epoch: int) -> None:
        """Resample glyphs and spacing every epoch."""
        self.offset = epoch

    def _render(self, word: str, rng: random.Random) -> np.ndarray:
        glyphs = []
        for ch in word:
            pool = self.glyphs[ALPHABET.index(ch.lower())]
            glyphs.append(pool[rng.randrange(len(pool))])

        # Wide, even spacing: the CTC decoder needs visible gaps between glyphs.
        gap = 9
        width = 24 + sum(GLYPH_SIZE + gap + 4 for _ in glyphs)
        canvas = np.zeros((IMAGE_HEIGHT, width), dtype=np.float32)
        x = 6
        for g in glyphs:
            size = GLYPH_SIZE + rng.randint(-2, 2)
            glyph_img = Image.fromarray((g * 255).astype(np.uint8)).resize(
                (size, size), Image.LANCZOS)
            glyph = np.asarray(glyph_img, dtype=np.float32) / 255.0
            y = (IMAGE_HEIGHT - size) // 2 + rng.randint(-2, 2)
            y = max(0, min(IMAGE_HEIGHT - size, y))
            canvas[y: y + size, x: x + size] = np.maximum(canvas[y: y + size, x: x + size], glyph)
            x += size + gap + rng.randint(-1, 1)
        # Trim the trailing blank columns, keep a small right margin.
        ink_cols = np.where(canvas.any(axis=0))[0]
        right = (ink_cols[-1] + 6) if len(ink_cols) else 12
        return canvas[:, :right]

    def _word_for(self, index: int, rng: random.Random) -> str:
        if self.mode == "random":
            return "".join(rng.choice(ALPHABET) for _ in range(rng.randint(3, MAX_LEN)))
        return self.words[index % len(self.words)]

    def __getitem__(self, index: int):
        """Deterministic per (index, epoch): a slot always yields a stable sample."""
        rng = random.Random(self.seed * 1_000_003 + self.offset * 7919 + index)
        word = self._word_for(index, rng)
        image = self._render(word, rng)

        mean, std = STATS["emnist-letters"]
        tensor = torch.from_numpy(image).unsqueeze(0)
        tensor = (tensor - mean[0]) / std[0]
        target = torch.tensor([ALPHABET.index(c) + 1 for c in word], dtype=torch.long)
        return tensor, target


def collate(batch):
    """Zero-pad images to the widest line; concatenate targets for CTC."""
    images, targets = zip(*batch)
    width = max(img.shape[-1] for img in images)
    padded = torch.zeros(len(images), 1, IMAGE_HEIGHT, width)
    for i, img in enumerate(images):
        padded[i, :, :, : img.shape[-1]] = img
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    flat_targets = torch.cat(targets)
    return padded, flat_targets, target_lengths


def greedy_decode(log_probs: torch.Tensor) -> list[str]:
    """CTC greedy decoding: argmax per timestep, collapse repeats, drop blanks."""
    best = log_probs.argmax(2)  # (T, N)
    texts = []
    for n in range(best.shape[1]):
        prev, chars = -1, []
        for t in range(best.shape[0]):
            k = int(best[t, n])
            if k != prev and k != 0:
                chars.append(ALPHABET[k - 1])
            prev = k
        texts.append("".join(chars))
    return texts


if __name__ == "__main__":
    ds = WordLineDataset(split="train", size=8)
    img, target = ds[0]
    print("image", tuple(img.shape), "target", target.tolist(),
          "word", "".join(ALPHABET[t - 1] for t in target.tolist()))
    print("vocabulary size", len(ds.words), ds.words[:12])
