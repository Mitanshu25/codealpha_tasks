# Handwritten Character Recognition

Project 3 - recognise handwritten characters with deep learning: digits and
letters with a CNN, whole words and text lines with a CRNN sequence model.

Every number below was measured on this code, on the official test splits.

---

## 1. Results

### Single character classification

| Model | Dataset | Classes | Test images | Test accuracy | Parameters | CPU training |
|---|---|---|---|---|---|---|
| HCRNet (CNN) | MNIST digits | 10 | 10,000 | **99.47 %** | 870,826 | ~2 min |
| HCRNet (CNN) | EMNIST letters | 26 | 20,800 | **95.10 %** | 874,938 | ~6 min |

Per-digit recall runs 98.99 % - 99.80 %; the residual MNIST errors are 5/6 and
9/7 confusions. Letters are harder: L (F1 0.76), I (0.77), G (0.88) and Q
(0.89) are the weakest, the usual look-alikes; P, M and Z are at 0.99 (see
per-class F1 in `artifacts/cnn_emnist_letters.test.json`).
Figures: `artifacts/cnn_mnist.confusion.png`,
`artifacts/cnn_mnist.samples.png` (green = correct, red = wrong).

### Word / text-line recognition

| Model | Input | Task | Result |
|---|---|---|---|
| CRNN (CNN + BiLSTM + CTC) | 32 px high handwritten word line, any width | read the line | **71.50 % words exact, 7.16 % CER** on 1,200 unseen random letter strings; **60.83 % exact, 9.03 % CER** on 600 real English words it never saw while training |

`artifacts/crnn_words.words.png` shows the model reading word lines it has never
seen; `artifacts/training_curves.png` shows every training run. The CRNN has
4.13 M parameters and takes ~19 min for 12 epochs on 4 CPU cores.

---

## 2. Project layout

```
hcr/
├── src/
│   ├── data.py        # MNIST + EMNIST loaders, augmentation, class names
│   ├── models.py      # HCRNet (CNN) and CRNN (CNN + BiLSTM + CTC)
│   ├── train.py       # train the character CNN
│   ├── evaluate.py    # test accuracy, per-class report, confusion matrix
│   ├── predict.py     # classify your own image files
│   ├── words.py       # word-line dataset composed from real EMNIST glyphs
│   ├── crnn_train.py  # train the CRNN with CTC
│   ├── crnn_eval.py   # word accuracy / character error rate + figure
│   └── plots.py       # training curves
├── tests/
│   └── test_smoke.py  # shapes, preprocessing, CTC decoding
├── artifacts/         # trained weights, metrics (JSON), figures
├── requirements.txt
├── run_all.sh         # reproduce every artefact
└── package.sh         # build the submission zip
```

## 3. Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# train (datasets download automatically on the first run)
python -m src.train --dataset mnist          --epochs 4 --out artifacts/cnn_mnist.pt
python -m src.train --dataset emnist-letters --epochs 6 --out artifacts/cnn_emnist_letters.pt

# measure on the official test splits
python -m src.evaluate --checkpoint artifacts/cnn_mnist.pt
python -m src.evaluate --checkpoint artifacts/cnn_emnist_letters.pt

# classify your own pictures - a photo, a scan or a screenshot
python -m src.predict --checkpoint artifacts/cnn_emnist_letters.pt --top 3 my_letter.png

# the sequence model
python -m src.crnn_train --epochs 12 --out artifacts/crnn_words.pt
python -m src.crnn_eval  --checkpoint artifacts/crnn_words.pt

# figures and tests
python -m src.plots && python -m pytest tests/ -q
```

`./run_all.sh` runs the whole pipeline in order.

## 4. How it works

**Preprocessing** (`predict.py`) - any picture is converted to grayscale,
auto-inverted when the ink is dark, cropped to the ink, scaled so its longer
side is 20 px, and centred by centre of mass in a 28x28 black frame: the
construction MNIST uses, which is why an ordinary photo works.

**HCRNet** (`models.py`) - two VGG-style blocks (32 then 64 filters, 3x3
convolutions, batch norm, max-pooling) and a 256-unit classifier with dropout.
About 0.87 M parameters, so it trains in minutes on a laptop CPU.

**Training** - AdamW, one-cycle learning rate (peak 3e-3), label smoothing 0.05,
random rotation/shift/scale augmentation, 10 % of the training split held out
for validation, best checkpoint kept by validation accuracy.

**CRNN** (`models.py`) - the standard image-to-sequence reader: CNN feature
extractor (32 -> 2 rows, width -> width/4 columns) -> 2-layer bidirectional
LSTM (256 units) -> linear layer over 27 symbols (26 letters + CTC blank).
Trained with `CTCLoss` and decoded greedily (argmax per timestep, collapse
repeats, drop blanks). CTC learns the alignment itself, so no character
bounding boxes are needed and lines of any length can be read.

**Where word data comes from** - real handwritten letters from EMNIST are
composed into word lines (`words.py`). Training uses random letter strings, so
the model cannot memorise a vocabulary; validation uses fresh random strings
and real English words it has never seen as a whole word.

## 5. Extending to full words and sentences

The pieces are already in place:

1. **Text-line detection** - any line detector (projection profile, contour
   grouping, or a small segmentation network) cuts a page into lines; each line
   goes to the CRNN at 32 px height and any width.
2. **Real word data** - swap `WordLineDataset` for IAM or CVL: the interface is
   one `(image, label_indices)` pair per sample, so `crnn_train.py` works
   unchanged.
3. **Better decoding** - replace greedy decoding with beam search plus a
   character n-gram language model; this typically cuts the character error rate
   by 20-30 % because it repairs dictionary words.
4. **Paragraphs** - stack line outputs in reading order; for whole pages an
   attention encoder-decoder (e.g. a transformer) handles multi-line context.

## 6. Notes and limitations

* EMNIST `letters` merges upper and lower case, giving 26 classes; the word
  model uses the same 26-letter alphabet.
* The word-line dataset is synthetic: real glyphs, generated layout. Its word
  accuracy measures the sequence model, not a production OCR reading scanned
  documents.
* Most remaining word errors are i/l and u/v confusions, which the case-merged
  EMNIST alphabet makes hard: those shapes differ mostly in height, and the
  32 px line normalisation compresses it. A repeated-letter rule or a small
  language model removes most of them.
* Everything runs on a CPU (4 cores, no GPU needed), which is why the models
  are deliberately compact.
