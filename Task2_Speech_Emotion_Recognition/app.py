"""Web app: upload a speech clip, get the predicted emotion.

Pages:
  /         upload form
  /predict  result of one clip
  /results  how well the model does on the test set
"""

import glob
import json
import os
import uuid

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import (Flask, abort, flash, redirect, render_template, request,
                   send_from_directory, url_for)

from src.features import (EMOTIONS, feature_variants, load_waveform,
                          mel_spectrogram)

MODEL_GLOB = "models/emotion_cnn*.keras"
METRICS_PATH = "models/metrics.json"
UPLOAD_DIR = "static/uploads"
ALLOWED = {"wav", "flac", "ogg", "mp3", "m4a", "aiff", "aif"}

app = Flask(__name__)
app.secret_key = "emotion-demo-secret"
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024   # 25 MB
os.makedirs(UPLOAD_DIR, exist_ok=True)

_models = None


def get_models():
    """Every model in the ensemble; their probabilities are averaged."""
    global _models
    if _models is None:
        import tensorflow as tf
        paths = sorted(glob.glob(MODEL_GLOB)) or ["models/emotion_cnn.keras"]
        _models = [tf.keras.models.load_model(p) for p in paths]
    return _models


def allowed(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED


def save_spectrogram(y, path):
    mel = mel_spectrogram(y)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
    ax.set_title("Mel spectrogram of the clip")
    ax.set_xlabel("frames")
    ax.set_ylabel("mel band")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


@app.route("/")
def index():
    return render_template("index.html", emotions=EMOTIONS)


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("audio")
    if file is None or file.filename == "":
        flash("Choose an audio file first.")
        return redirect(url_for("index"))
    if not allowed(file.filename):
        flash("Unsupported file. Use wav, flac, ogg, mp3, m4a or aiff.")
        return redirect(url_for("index"))

    stem = uuid.uuid4().hex
    ext = file.filename.rsplit(".", 1)[1].lower()
    audio_name = f"{stem}.{ext}"
    audio_path = os.path.join(UPLOAD_DIR, audio_name)
    file.save(audio_path)

    try:
        y = load_waveform(audio_path)
        # average the start, middle and end window: one unlucky window
        # should not decide the answer
        mfcc, prosody = feature_variants(audio_path)
        proba = np.mean(
            [m.predict([mfcc, prosody], verbose=0).mean(axis=0)
             for m in get_models()], axis=0).astype(float)
    except Exception as exc:                     # bad or silent audio file
        os.remove(audio_path)
        flash(f"Could not read that audio file. {exc}")
        return redirect(url_for("index"))

    ranked = sorted(
        ({"emotion": EMOTIONS[i], "prob": round(float(p), 4)}
         for i, p in enumerate(proba)),
        key=lambda d: d["prob"], reverse=True)

    image_name = f"{stem}.png"
    save_spectrogram(y, os.path.join(UPLOAD_DIR, image_name))

    return render_template(
        "predict.html",
        emotions=EMOTIONS,
        ranked=ranked,
        top=ranked[0],
        audio_name=audio_name,
        image_name=image_name,
        filename=file.filename,
        seconds=round(len(y) / 22050, 2),
    )


@app.route("/results")
def results():
    if not os.path.exists(METRICS_PATH):
        return render_template("results.html", metrics=None)
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    return render_template("results.html", metrics=metrics)


@app.route("/uploads/<path:name>")
def uploads(name):
    if not os.path.exists(os.path.join(UPLOAD_DIR, name)):
        abort(404)
    return send_from_directory(UPLOAD_DIR, name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000, debug=False)
