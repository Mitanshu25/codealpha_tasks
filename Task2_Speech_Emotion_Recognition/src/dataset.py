"""Turn a folder of RAVDESS .wav files into MFCC and prosody features."""

import os
import numpy as np

try:
    from .features import (FEATURE_VERSION, FRAMES, N_CHANNELS, N_MFCC,
                           PROSODY_DIM, extract_window, load_waveform,
                           EMOTIONS, RAVDESS_CODE)
except ImportError:  # when run as a plain script
    from features import (FEATURE_VERSION, FRAMES, N_CHANNELS, N_MFCC,
                          PROSODY_DIM, extract_window, load_waveform,
                          EMOTIONS, RAVDESS_CODE)

SHAPE = (N_MFCC, FRAMES, N_CHANNELS)


def find_speech_files(root):
    """Find RAVDESS speech clips (modality 03, vocal channel 01)."""
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if not name.lower().endswith(".wav"):
                continue
            parts = name.split("-")
            if len(parts) < 7:
                continue
            if parts[0] != "03":        # 03 = speech
                continue
            if parts[2] not in RAVDESS_CODE:
                continue
            paths.append(os.path.join(dirpath, name))
    return sorted(paths)


def actor_of(path):
    """Actor number (1-24) from a RAVDESS filename."""
    return int(os.path.basename(path).split("-")[6].split(".")[0])


def build(root, cache="data/features.npz"):
    files = find_speech_files(root)
    if not files:
        raise SystemExit(f"No RAVDESS speech files found under {root}")

    if os.path.exists(cache):
        try:
            d = np.load(cache, allow_pickle=False)
            version = int(d["version"]) if "version" in d else 0
            if (version == FEATURE_VERSION and len(d["X"]) == len(files)
                    and d["X"].shape[1:] == SHAPE
                    and d["P"].shape[1] == PROSODY_DIM):
                print(f"Using cached features {cache} ({len(files)} clips)")
                return d["X"], d["P"], d["y"], files
            print(f"Cached features are out of date (version {version}); rebuilding")
        except Exception as exc:                # damaged cache
            print(f"Could not read {cache}: {exc}; rebuilding")

    X, P, y, used = [], [], [], []
    for i, p in enumerate(files, 1):
        name = os.path.basename(p)
        m, pros = extract_window(load_waveform(p))
        X.append(m)
        P.append(pros)
        y.append(RAVDESS_CODE[name.split("-")[2]])
        used.append(p)
        if i % 200 == 0:
            print(f"  {i}/{len(files)} clips")

    X = np.stack(X)                              # (n, 40, 130, 3)
    P = np.stack(P).astype("float32")            # (n, PROSODY_DIM)
    y = np.asarray(y, dtype="int32")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, X=X, P=P, y=y, version=np.int32(FEATURE_VERSION))
    np.save("data/files.npy", np.asarray(used))
    print(f"Saved {X.shape[0]} clips, shape {X.shape} + prosody {P.shape} -> {cache}")
    return X, P, y, used


if __name__ == "__main__":
    import sys
    build(sys.argv[1] if len(sys.argv) > 1 else "data/ravdess")
