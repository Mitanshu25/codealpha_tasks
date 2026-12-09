"""Draw a digit or letter in the browser and get a live prediction.

Run from the project folder (the one that contains src/ and artifacts/):

    pip install flask
    python app.py

then open http://127.0.0.1:5000
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from src.predict import load_model, predict, preprocess

ROOT = Path(__file__).resolve().parent

CHECKPOINTS = {
    "digits": ROOT / "artifacts" / "cnn_mnist.pt",
    "letters": ROOT / "artifacts" / "cnn_emnist_letters.pt",
}

app = Flask(__name__, static_folder=str(ROOT / "static"))

# Load both models once at start-up so every request is fast.
MODELS = {name: load_model(path) for name, path in CHECKPOINTS.items()}


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/predict")
def predict_route():
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "digits")
    data_url = payload.get("image", "")

    if mode not in MODELS:
        return jsonify(error=f"unknown mode: {mode}"), 400
    if "," not in data_url:
        return jsonify(error="no image received"), 400

    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        image = Image.open(io.BytesIO(raw)).convert("L")
    except Exception:
        return jsonify(error="could not read the image"), 400

    # Nothing drawn yet: the board is plain black.
    if image.getextrema()[1] < 30:
        return jsonify(empty=True)

    model, ckpt = MODELS[mode]
    batch = preprocess(image, ckpt["dataset"]).unsqueeze(0)
    results = predict(model, batch, ckpt["classes"], top=3)
    return jsonify(
        empty=False,
        results=[{"label": label, "confidence": conf} for label, conf in results],
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
