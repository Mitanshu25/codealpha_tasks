#!/usr/bin/env bash
# Rebuild every artefact from scratch:  ./run_all.sh
set -euo pipefail

PY=${PY:-python}
DATA=${DATA:-data}

echo "== 1/6  digit CNN (MNIST) =="
$PY -m src.train --dataset mnist --epochs 4 --data "$DATA" --out artifacts/cnn_mnist.pt

echo "== 2/6  letter CNN (EMNIST letters) =="
$PY -m src.train --dataset emnist-letters --epochs 6 --data "$DATA" \
    --out artifacts/cnn_emnist_letters.pt

echo "== 3/6  test-split evaluation =="
$PY -m src.evaluate --checkpoint artifacts/cnn_mnist.pt --data "$DATA"
$PY -m src.evaluate --checkpoint artifacts/cnn_emnist_letters.pt --data "$DATA"

echo "== 4/6  CRNN word reader =="
$PY -m src.crnn_train --epochs 12 --data "$DATA" --out artifacts/crnn_words.pt

echo "== 5/6  CRNN evaluation =="
$PY -m src.crnn_eval --checkpoint artifacts/crnn_words.pt --data "$DATA"

echo "== 6/6  figures =="
$PY -m src.plots

echo "done - see artifacts/"
