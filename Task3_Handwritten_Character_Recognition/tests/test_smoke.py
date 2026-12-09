"""Smoke tests: shapes, preprocessing and CTC decoding.

Run with:  python -m pytest tests/ -q      (or: python tests/test_smoke.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import CRNN, HCRNet, count_parameters  # noqa: E402
from src.predict import preprocess  # noqa: E402
from src.words import greedy_decode  # noqa: E402


def test_cnn_shape():
    model = HCRNet(26)
    out = model(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 26)
    assert 500_000 < count_parameters(model) < 2_000_000


def test_crnn_shape():
    model = CRNN(26)
    out = model(torch.randn(2, 1, 32, 160))  # (T, N, C+1)
    assert out.shape[1:] == (2, 27)
    assert out.shape[0] == 160 // 4


def test_preprocess_inverts_dark_ink():
    # Black digits on a white page must come out bright, 28x28, normalised.
    arr = 255 * np.ones((64, 64), dtype=np.uint8)
    arr[20:44, 20:44] = 0
    tensor = preprocess(Image.fromarray(arr), "mnist")
    assert tensor.shape == (1, 28, 28)
    assert tensor.max() > 1.0          # ink is bright after inversion
    assert tensor.min() < -0.4         # background is dark


def test_greedy_decode_collapses_repeats_and_blanks():
    # 3 timesteps, 1 sample, 27 classes: blank, 'a'(1), blank -> "a"
    log_probs = torch.full((3, 1, 27), -10.0)
    log_probs[0, 0, 0] = 0.0
    log_probs[1, 0, 1] = 0.0
    log_probs[2, 0, 0] = 0.0
    assert greedy_decode(log_probs) == ["a"]


if __name__ == "__main__":
    test_cnn_shape()
    test_crnn_shape()
    test_preprocess_inverts_dark_ink()
    test_greedy_decode_collapses_repeats_and_blanks()
    print("all smoke tests passed")
