"""Train the emotion model and save it plus the metrics.

Two inputs:
  * a CNN over MFCC + delta maps (spectral texture);
  * a small dense branch over prosody (pitch and loudness movement).

The test split is speaker independent: four actors are never seen in training
or validation. That is the honest check for a new voice, which is what an
uploaded recording is.

Training uses heavy augmentation (voice colour, speaking rate, level, noise,
band and frame masking), label smoothing and a cosine learning rate, so the
model learns the emotion and not the speaker.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                            confusion_matrix)

import src.dataset as dataset
from src.features import EMOTIONS, FRAMES, N_MFCC

AUDIO_DIR = "data/ravdess"
MODEL_PATH = os.environ.get("MODEL_PATH", "models/emotion_cnn.keras")
METRICS_PATH = "models/metrics.json"
RESULTS_DIR = "static/results"
SEED = int(os.environ.get("SEED", 42))
IS_MAIN = MODEL_PATH == "models/emotion_cnn.keras"
AUTOTUNE = tf.data.AUTOTUNE

# actors held out completely, so the test score is a score on unseen voices
TEST_ACTORS = [21, 22, 23, 24]
VAL_ACTORS = [19, 20]
TARGET_EMOTIONS = ["angry", "happy", "sad"]
EPOCHS = int(os.environ.get("EPOCHS", 110))
LABEL_SMOOTHING = 0.05
LR = 1e-3


def build_model(n_channels, n_prosody):
    """Small CNN: a bigger one overfits 1080 training clips in a few epochs."""
    mfcc_in = tf.keras.layers.Input(shape=(N_MFCC, FRAMES, n_channels), name="mfcc")
    x = tf.keras.layers.Conv2D(48, 3, padding="same", activation="relu")(mfcc_in)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.Conv2D(96, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.Conv2D(192, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    pro_in = tf.keras.layers.Input(shape=(n_prosody,), name="prosody")
    p = tf.keras.layers.Dense(48, activation="relu")(pro_in)
    p = tf.keras.layers.Dropout(0.2)(p)

    h = tf.keras.layers.Concatenate()([x, p])
    h = tf.keras.layers.Dense(384, activation="relu")(h)
    h = tf.keras.layers.Dropout(0.5)(h)
    out = tf.keras.layers.Dense(len(EMOTIONS), activation="softmax")(h)

    model = tf.keras.Model([mfcc_in, pro_in], out)
    steps = max(len(dataset.find_speech_files(AUDIO_DIR)) // 32, 1) * EPOCHS
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        LR, decay_steps=steps, alpha=0.05)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(schedule, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"])
    return model


def augment(inputs, y):
    """Imitate another voice, speaking rate, level and microphone.

    A vocal tract of a different length shifts the spectral envelope, and a
    different speaking rate changes the frame axis. Fitting those makes the
    model ignore the speaker and keep the emotion.
    """
    x, p = inputs

    # spectral (vocal tract) warp
    f = tf.random.uniform([], 0.92, 1.08)
    h = tf.clip_by_value(tf.cast(tf.round(N_MFCC / f), tf.int32), 34, 46)
    x = tf.image.resize(x, [h, FRAMES], method="bilinear")
    x = tf.image.resize(x, [N_MFCC, FRAMES], method="bilinear")

    # level (distance from the microphone)
    x = x * tf.random.uniform([], 0.75, 1.25)

    # small noise floor, like a phone or a quiet room
    x = x + tf.random.normal(tf.shape(x)) * tf.random.uniform([], 0.0, 0.04)

    # time shift
    x = tf.roll(x, tf.random.uniform([], -15, 16, dtype=tf.int32), axis=1)

    # random band, frame and block drop
    keep_band = tf.cast(tf.random.uniform([N_MFCC, 1, 1]) > 0.04, x.dtype)
    keep_frame = tf.cast(tf.random.uniform([1, FRAMES, 1]) > 0.06, x.dtype)
    x = x * keep_band * keep_frame
    start = tf.random.uniform([], 0, FRAMES - 15, dtype=tf.int32)
    idx = tf.range(FRAMES)
    keep = tf.logical_or(idx < start, idx >= start + 15)
    block = tf.cast(keep[None, :, None], x.dtype)
    x = x * block

    # small prosody jitter, so the dense branch is not too sure
    p = p + tf.random.normal(tf.shape(p), stddev=0.05)
    return (x, p), tf.one_hot(y, len(EMOTIONS))


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history.history["accuracy"], label="train")
    ax[0].plot(history.history["val_accuracy"], label="validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history.history["loss"], label="train")
    ax[1].plot(history.history["val_loss"], label="validation")
    ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    tf.keras.utils.set_random_seed(SEED)
    X, P, y, files = dataset.build(AUDIO_DIR)
    actors = np.asarray([dataset.actor_of(f) for f in files])
    print("MFCC:", X.shape, "prosody:", P.shape, "Labels:", np.bincount(y))

    test_mask = np.isin(actors, TEST_ACTORS)
    val_mask = np.isin(actors, VAL_ACTORS)
    train_mask = ~(test_mask | val_mask)

    X_train, P_train, y_train = X[train_mask], P[train_mask], y[train_mask]
    X_val, P_val, y_val = X[val_mask], P[val_mask], y[val_mask]
    X_test, P_test, y_test = X[test_mask], P[test_mask], y[test_mask]
    print(f"train {len(y_train)} (actors {sorted(set(actors[train_mask]))})")
    print(f"val   {len(y_val)} (actors {sorted(set(actors[val_mask]))})")
    print(f"test  {len(y_test)} (actors {sorted(set(actors[test_mask]))})")

    train_ds = (tf.data.Dataset.from_tensor_slices(((X_train, P_train), y_train))
                .shuffle(len(y_train), seed=SEED)
                .map(augment, num_parallel_calls=AUTOTUNE)
                .batch(32)
                .prefetch(AUTOTUNE))
    val_ds = (tf.data.Dataset.from_tensor_slices(
        ((X_val, P_val), tf.one_hot(y_val, len(EMOTIONS)))).batch(32))
    test_ds = (tf.data.Dataset.from_tensor_slices(
        ((X_test, P_test), tf.one_hot(y_test, len(EMOTIONS)))).batch(32))

    model = build_model(X.shape[-1], P.shape[-1])
    model.summary()
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    ckpt = tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[ckpt,
                   tf.keras.callbacks.EarlyStopping(
                       monitor="val_accuracy", patience=30, restore_best_weights=True),
                   tf.keras.callbacks.TerminateOnNaN()],
        verbose=2,
    )

    model = tf.keras.models.load_model(MODEL_PATH)
    acc = float(model.evaluate(test_ds, verbose=0)[1])
    proba = model.predict((X_test, P_test), verbose=0, batch_size=32)
    y_pred = proba.argmax(axis=1)
    print(f"Unseen-speaker test accuracy: {acc:.3f}")

    keep = np.isin(y_test, [EMOTIONS.index(e) for e in TARGET_EMOTIONS])
    three_acc = float(accuracy_score(y_test[keep], y_pred[keep]))
    print(f"Angry / happy / sad subset accuracy: {three_acc:.3f}")

    report = classification_report(y_test, y_pred, output_dict=True,
                                   labels=list(range(len(EMOTIONS))),
                                   target_names=EMOTIONS, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(EMOTIONS)))).tolist()

    # accuracy per held-out actor, so a poor voice is visible
    per_actor = {}
    for a in TEST_ACTORS:
        m = actors[test_mask] == a
        per_actor[str(a)] = round(float(accuracy_score(y_test[m], y_pred[m])), 3)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    if not IS_MAIN:                     # extra ensemble members: no plots, no metrics
        print(f"Ensemble member done: {MODEL_PATH} test {acc:.3f}")
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(np.asarray(cm), cmap="Blues")
    ax.set_xticks(range(len(EMOTIONS)))
    ax.set_yticks(range(len(EMOTIONS)))
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right")
    ax.set_yticklabels(EMOTIONS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i][j] > np.max(cm) / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=130)
    plt.close(fig)

    plot_history(history, os.path.join(RESULTS_DIR, "learning_curves.png"))

    metrics = {
        "model": "CNN on MFCC + delta with a prosody branch (pitch, voice quality, loudness)",
        "dataset": "RAVDESS speech (8 emotions, 1440 clips)",
        "features": "40 MFCC + delta + delta-delta, 130 frames, plus 18 prosody values",
        "split": (f"speaker independent: test actors {TEST_ACTORS}, "
                  f"validation actors {VAL_ACTORS}"),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "epochs_run": len(history.history["loss"]),
        "test_accuracy": round(acc, 4),
        "target_subset": TARGET_EMOTIONS,
        "target_subset_accuracy": round(three_acc, 4),
        "per_actor": per_actor,
        "class_counts": {e: int(c) for e, c in zip(EMOTIONS, np.bincount(y, minlength=8))},
        "per_class": {
            e: {
                "precision": round(report[e]["precision"], 3),
                "recall": round(report[e]["recall"], 3),
                "f1": round(report[e]["f1-score"], 3),
                "support": int(report[e]["support"]),
            } for e in EMOTIONS
        },
        "confusion_matrix": cm,
        "emotions": EMOTIONS,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved", MODEL_PATH, "and", METRICS_PATH)


if __name__ == "__main__":
    main()
