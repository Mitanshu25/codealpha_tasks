# Speech Emotion Recognition

A small CNN reads a speech clip and names the emotion. It uses 8 emotions:
angry, calm, disgust, fearful, happy, neutral, sad, surprised.

The model was trained on RAVDESS speech. The test voices were never in training.

## What is in this zip

```
app.py            web site
predict.py        command line test for one clip
train.py          training script
src/              feature code and data loader
models/           3 trained models (the ensemble) + metrics.json
templates/        web pages
static/           style sheet and result images
test_audio/       8 test clips, one for each emotion
requirements.txt  Python packages
```

The data folder is not in this zip. You only need it to train again.

## Run it

Python 3.14 is fine.

### 1. Make a virtual environment

```
cd emotion-recognition
python -m venv .venv
```

### 2. Turn it on

Windows:

```
.venv\Scripts\activate
```

macOS and Linux:

```
source .venv/bin/activate
```

### 3. Install the packages

```
pip install -r requirements.txt
```

### 4. Start the web site

```
python app.py
```

Open `http://127.0.0.1:3000` in your browser. Choose a clip and press the button.

### 5. Or test one clip from the command line

```
python predict.py test_audio/neutral.wav
```

The script prints the chance for each of the 8 emotions.

### 6. Test all 8 clips at once

Windows:

```
for %f in (test_audio\*.wav) do python predict.py "%f"
```

macOS and Linux:

```
for f in test_audio/*.wav; do echo "$f"; python predict.py "$f"; done
```

## Train again (optional)

This needs the RAVDESS audio in `data/ravdess/`. Get it from
https://zenodo.org/records/1188976 (file `Audio_Speech_Actors_01-24.zip`).

```
python train.py
```

To train more models for the ensemble, set a seed and a path:

Windows:

```
set SEED=45
set MODEL_PATH=models/emotion_cnn_s45.keras
python train.py
```

macOS and Linux:

```
SEED=45 MODEL_PATH=models/emotion_cnn_s45.keras python train.py
```

The app and `predict.py` use every file that matches `models/emotion_cnn*.keras`
and average their answers.

## How well it does

Test on 4 voices it never heard: about 70% right out of 8 emotions.
A person guessing would be right about 12% of the time.

Results are not perfect. Happy is often read as neutral, and fearful as sad.
A short or noisy clip is harder.
