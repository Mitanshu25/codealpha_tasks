"""Compare one audio file against the whole ensemble, the way the app does it."""

import glob
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from src.features import EMOTIONS, feature_variants

MODEL_GLOB = os.environ.get("MODEL_GLOB", "models/emotion_cnn*.keras")


def models():
    import tensorflow as tf
    paths = sorted(glob.glob(MODEL_GLOB))
    if not paths:
        raise SystemExit(f"No models match {MODEL_GLOB}")
    return [tf.keras.models.load_model(p) for p in paths]


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python predict.py path/to/clip.wav")
    nets = models()
    mfcc, prosody = feature_variants(sys.argv[1])
    proba = np.mean([m.predict([mfcc, prosody], verbose=0).mean(axis=0)
                     for m in nets], axis=0)
    order = np.argsort(proba)[::-1]
    print(f"Prediction ({len(nets)} models):")
    for i in order:
        print(f"  {EMOTIONS[i]:<10} {proba[i] * 100:5.1f}%")


if __name__ == "__main__":
    main()
