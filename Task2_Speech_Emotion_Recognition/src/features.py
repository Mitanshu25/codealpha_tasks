"""Audio loading and feature extraction.

The same code is used at training time and at prediction time, so the model
always sees input in the same format.

Two kinds of features are extracted from each 3 s window:

  * a CNN map of 40 MFCCs with delta and delta-delta (40 x 130 x 3);
  * a short prosody vector: pitch height and movement, loudness movement,
    brightness and speaking rate. MFCCs alone confuse sad with disgust,
    because both are low-energy; pitch and loudness contours separate them.

Preprocessing: trailing and leading silence is trimmed, the window is centred
on the loudest part of the speech, and every clip is peak-normalised, so a
quiet phone recording and a studio file look alike.
"""

import numpy as np
import librosa

SAMPLE_RATE = 22050
DURATION = 3.0          # seconds used per clip
N_MFCC = 40
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
TRIM_TOP_DB = 30        # silence removal threshold
F0_MIN, F0_MAX = 65.0, 400.0
FRAMES = int(SAMPLE_RATE * DURATION / HOP_LENGTH) + 1   # 130
N_CHANNELS = 3          # MFCC + delta + delta-delta
PROSODY_DIM = 18
FEATURE_VERSION = 4     # bump when the feature extraction changes

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

# RAVDESS filename code -> label index
RAVDESS_CODE = {
    "01": 0, "02": 1, "03": 2, "04": 3,
    "05": 4, "06": 5, "07": 6, "08": 7,
}


def _clean(path, sr=SAMPLE_RATE):
    """Load, trim silence and peak-normalise. Returns the whole clip."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    if y.size == 0:
        raise ValueError("The file has no audio.")

    trimmed, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB,
                                     frame_length=N_FFT, hop_length=256)
    if trimmed.size > sr * 0.2:              # keep the trim only if speech is left
        y = trimmed

    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak
    return y.astype("float32")


def load_waveform(path, sr=SAMPLE_RATE, duration=DURATION):
    """Fixed-length window of speech, centred on the loudest half second."""
    y = _clean(path, sr)
    target = int(sr * duration)
    if y.size > target:
        rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=256)[0]
        centre = int(np.argmax(rms)) * 256
        start = int(np.clip(centre - target // 2, 0, y.size - target))
        y = y[start:start + target]
    elif y.size < target:
        y = np.pad(y, (0, target - y.size))
    return y.astype("float32")


def mfcc_from_waveform(y, sr=SAMPLE_RATE):
    """Return a normalised (N_MFCC, FRAMES, N_CHANNELS) feature map."""
    m = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT,
        hop_length=HOP_LENGTH, n_mels=N_MELS,
    )
    blocks = [m,
              librosa.feature.delta(m, width=9),
              librosa.feature.delta(m, width=9, order=2)]

    # measure only on frames that carry sound
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    n = min(len(rms), m.shape[1])
    if n and float(rms[:n].max()) > 0:
        valid = rms[:n] > float(rms[:n].max()) * 0.01
    else:
        valid = np.ones(max(n, 1), dtype=bool)
    if not valid.any():
        valid = np.ones_like(valid)

    out = []
    for b in blocks:
        nb = min(len(valid), b.shape[1])
        if nb == 0:
            nb = b.shape[1]
        vb = valid[:nb] if len(valid) >= nb else np.ones(nb, dtype=bool)
        mu = float(b[:, :nb][:, vb].mean()) if vb.any() else 0.0
        sd = float(b[:, :nb][:, vb].std()) if vb.any() else 0.0
        b = (b - mu) / (sd + 1e-6)
        if b.shape[1] < FRAMES:                 # repeat the edge, not zeros
            b = np.pad(b, ((0, 0), (0, FRAMES - b.shape[1])), mode="edge")
        else:
            b = b[:, :FRAMES]
        out.append(b)

    return np.stack(out, axis=-1).astype("float32")


def _frame_curves(y, sr=SAMPLE_RATE):
    """Per-frame loudness, zero crossing, brightness and pitch."""
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT,
                                             hop_length=HOP_LENGTH)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT,
                                                 hop_length=HOP_LENGTH)[0]
    f0 = librosa.yin(y, fmin=F0_MIN, fmax=F0_MAX, sr=sr,
                     frame_length=N_FFT, hop_length=HOP_LENGTH)
    n = min(len(rms), len(zcr), len(centroid), len(f0))
    return rms[:n], zcr[:n], centroid[:n], f0[:n]


def _slope(values):
    """Least squares slope per frame, scaled down so it stays near 1."""
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype="float64")
    s = float(np.polyfit(x, values, 1)[0])
    return float(np.tanh(s * 10.0))


def prosody_vector(y, sr=SAMPLE_RATE):
    """Pitch, voice quality, loudness and rate, as a fixed-size vector.

    Sad, calm and neutral are all low energy, so loudness alone mixes them up.
    Jitter (pitch wobble), shimmer (level wobble), flatness and the rise or
    fall of the pitch over the phrase tell them apart: a sad voice is steady
    and falls, a fearful voice shakes and rises.
    """
    rms, zcr, centroid, f0 = _frame_curves(y, sr)
    if len(rms) < 4:
        return np.zeros(PROSODY_DIM, dtype="float32")

    peak = float(rms.max())
    if peak <= 0:
        return np.zeros(PROSODY_DIM, dtype="float32")
    loud = rms / peak
    active = loud > 0.02
    if not active.any():
        active = np.ones_like(loud, dtype=bool)

    voiced = active & (f0 > F0_MIN * 1.01) & (f0 < F0_MAX * 0.99)
    if voiced.any():
        lf = np.log2(f0[voiced])
        base = float(np.median(lf))
        rel = np.zeros_like(lf)
        idx = np.where(voiced)[0]
        # subtract the speaker's median pitch: only the movement is kept
        rel = lf - base
        f0_mean = float(np.mean(rel))
        f0_std = float(np.std(rel))
        f0_range = float(rel.max() - rel.min())
        f0_slope = _slope(rel)
        voiced_frac = float(len(idx) / len(rms))
    else:
        f0_mean = f0_std = f0_range = f0_slope = 0.0
        voiced_frac = 0.0

    loud_active = loud[active]
    energy_mean = float(np.mean(loud_active))
    energy_std = float(np.std(loud_active))
    energy_slope = _slope(loud_active)

    # rough speaking rate: loudness peaks per second
    try:
        from scipy.signal import find_peaks
        peaks = find_peaks(loud, height=0.15, distance=6)[0]
        rate = float(len(peaks) / (len(loud) * HOP_LENGTH / sr))
    except Exception:
        rate = 0.0

    # jitter and shimmer: frame to frame wobble of pitch and level
    lf = np.log2(np.where(f0 > 0, f0, 1.0))
    both = voiced[:-1] & voiced[1:]
    jitter = float(np.mean(np.abs(np.diff(lf))[both])) if both.any() else 0.0
    shimmer = float(np.mean(np.abs(np.diff(loud))[both])) if both.any() else 0.0

    # pitch rise or fall across the phrase (last third minus first third)
    rise_fall = 0.0
    speaker_voiced = np.where(voiced)[0]
    if speaker_voiced.size >= 6:
        rel_v = lf[speaker_voiced] - float(np.median(lf[voiced]))
        third = max(len(rel_v) // 3, 1)
        rise_fall = float(np.mean(rel_v[-third:]) - np.mean(rel_v[:third]))

    # noise-like colour and frame to frame change of the spectrum
    spec = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    if spec.size:
        spec = spec / (float(spec.max()) + 1e-9)
        flux_frames = np.abs(np.diff(spec, axis=1))
        flux_mean = float(np.mean(flux_frames)) if flux_frames.size else 0.0
        flux_std = float(np.std(flux_frames)) if flux_frames.size else 0.0
    else:
        flux_mean = flux_std = 0.0
    flat = librosa.feature.spectral_flatness(y=y, n_fft=N_FFT,
                                            hop_length=HOP_LENGTH)[0]
    n_flat = min(len(flat), len(active))
    flatness = float(np.mean(flat[:n_flat][active[:n_flat]])) if n_flat and active[:n_flat].any() else 0.0
    pause_frac = 1.0 - float(np.mean(active))

    v = np.array([
        f0_mean, f0_std, f0_range, f0_slope, voiced_frac,
        energy_mean, energy_std, energy_slope,
        float(np.mean(zcr[active])), float(np.mean(centroid[active]) / (sr / 2)),
        np.tanh(rate / 8.0),
        np.tanh(jitter * 20.0), np.tanh(shimmer * 4.0), np.tanh(rise_fall),
        pause_frac, np.tanh(flux_mean * 10.0), np.tanh(flux_std * 10.0),
        np.tanh(flatness * 10.0),
    ], dtype="float32")
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def extract_window(y, sr=SAMPLE_RATE):
    """Both feature kinds for one fixed 3 s window."""
    return mfcc_from_waveform(y, sr), prosody_vector(y, sr)


def feature_variants(path, n_windows=5):
    """Features for several windows of a clip: (mfcc, prosody) arrays.

    An upload may put the strongest speech anywhere in the file, so the app
    averages the predictions of five windows across the clip.
    """
    y = _clean(path)
    target = int(SAMPLE_RATE * DURATION)
    starts = np.linspace(0, max(y.size - target, 0), n_windows).astype(int)
    mfccs, pros = [], []
    for s in starts:
        w = y[s:s + target]
        if w.size < target:
            w = np.pad(w, (0, target - w.size))
        m, p = extract_window(w)
        mfccs.append(m)
        pros.append(p)
    return np.stack(mfccs), np.stack(pros)


def mfcc_from_file(path):
    y = load_waveform(path)
    return mfcc_from_waveform(y)


def mel_spectrogram(y, sr=SAMPLE_RATE):
    """Log mel spectrogram, used for the picture on the result page."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                        hop_length=HOP_LENGTH, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=np.max)
