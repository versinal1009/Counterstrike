"""
features.py — SHARED between Kaggle training and the web app.

GOLDEN RULE: training and the app must import THIS file. If you change
anything here (sample rate, window size, features), you must retrain.

Pipeline for one recording:
    load_audio(path)            -> 16 kHz mono float32, peak-normalised
    make_windows(y)             -> 1 s windows every 0.5 s (start times kept)
    is_silent(window)           -> skip windows with almost no speech
    extract_features(window)    -> 140 numbers (70 features x mean/std)
    windows_features(y)         -> all of the above for a whole clip
"""
import sys
import types

# --- Resampler: always scipy "polyphase", never librosa's default soxr.
# 1) Windows Smart App Control can block soxr's DLL, so register a stand-in if it can't load.
# 2) soxr_hq's anti-alias filter removes the 7.5-8 kHz band that model v1.0 relies on, so genuine
#    44.1 kHz / MP3 recordings looked fake. polyphase keeps it. Training clips were already 16 kHz
#    (never resampled), so this changes nothing the model learned.
try:
    import soxr  # noqa: F401
except Exception:
    sys.modules["soxr"] = types.ModuleType("soxr")
RES_TYPE = "polyphase"

import numpy as np
import librosa

# ---------------------------------------------------------------- config
SR = 16000            # sample rate everything is converted to
WIN_S = 1.0           # window length (seconds)
HOP_S = 0.5           # window step (seconds)
N_FFT = 512           # 32 ms frames
HOP_LENGTH = 160      # 10 ms hop
N_MELS = 40
N_MFCC = 20
CONTRAST_BANDS = 6    # -> 7 rows of spectral contrast
CONTRAST_FMIN = 100.0 # 100 * 2**6 = 6400 Hz < 8000 Hz Nyquist (must stay below)

SILENCE_DB = -35.0        # frame counts as speech if louder than this (dB below clip peak)
MIN_SPEECH_FRACTION = 0.25  # window is "silent" if fewer speech frames than this

ALLOWED_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".mp4", ".mov"}
MIN_DURATION_S = 2.0
MAX_DURATION_S = 30.0

FEATURE_CONFIG = dict(
    SR=SR, WIN_S=WIN_S, HOP_S=HOP_S, N_FFT=N_FFT, HOP_LENGTH=HOP_LENGTH,
    N_MELS=N_MELS, N_MFCC=N_MFCC, CONTRAST_BANDS=CONTRAST_BANDS,
    CONTRAST_FMIN=CONTRAST_FMIN, SILENCE_DB=SILENCE_DB,
    MIN_SPEECH_FRACTION=MIN_SPEECH_FRACTION, VERSION="1.0",
)

_BASE_NAMES = (
    [f"mfcc_{i}" for i in range(N_MFCC)]
    + [f"dmfcc_{i}" for i in range(N_MFCC)]
    + [f"ddmfcc_{i}" for i in range(N_MFCC)]
    + ["centroid", "rolloff"]
    + [f"contrast_{i}" for i in range(CONTRAST_BANDS + 1)]
    + ["zcr"]
)
FEATURE_NAMES = [f"{n}_mean" for n in _BASE_NAMES] + [f"{n}_std" for n in _BASE_NAMES]
N_FEATURES = len(FEATURE_NAMES)  # 140


# ---------------------------------------------------------------- loading
def peak_normalize(y):
    """Scale so the loudest sample is 0.95. Done on the WHOLE clip, never per window."""
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y / peak * 0.95).astype(np.float32) if peak > 1e-6 else y.astype(np.float32)


def load_audio(path, sr=SR):
    """Any supported file -> 16 kHz mono float32. MP3/M4A/OGG need ffmpeg installed.
    NOTE: no silence trimming here — it would shift timeline timestamps."""
    y, _ = librosa.load(path, sr=sr, mono=True, res_type=RES_TYPE)
    return peak_normalize(y)


# ---------------------------------------------------------------- windows
def make_windows(y, sr=SR, win_s=WIN_S, hop_s=HOP_S):
    """Return (starts_in_seconds, list_of_windows). Adds a final window aligned to the
    end of the clip so the last ~0.5 s is not ignored. Clips < 1 s give no windows."""
    wl, hl = int(win_s * sr), int(hop_s * sr)
    if len(y) < wl:
        return np.array([]), []
    starts = list(range(0, len(y) - wl + 1, hl))
    if len(y) - (starts[-1] + wl) > hl // 2:      # leftover tail > 0.25 s
        starts.append(len(y) - wl)
    return np.array(starts) / sr, [y[s:s + wl] for s in starts]


def is_silent(window):
    """True if the window has too little speech to be scored.
    Works because the whole clip was peak-normalised first (dB is relative to clip peak)."""
    rms = librosa.feature.rms(y=window, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    db = 20 * np.log10(rms + 1e-10)
    return float(np.mean(db > SILENCE_DB)) < MIN_SPEECH_FRACTION


# ---------------------------------------------------------------- features
def extract_features(window, sr=SR):
    """One 1 s window -> 140 float32 numbers (70 frame-level features, mean + std)."""
    S = np.abs(librosa.stft(window, n_fft=N_FFT, hop_length=HOP_LENGTH))
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=N_MELS)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    d1 = librosa.feature.delta(mfcc, order=1)
    d2 = librosa.feature.delta(mfcc, order=2)
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr)
    contrast = librosa.feature.spectral_contrast(
        S=S, sr=sr, n_bands=CONTRAST_BANDS, fmin=CONTRAST_FMIN)
    zcr = librosa.feature.zero_crossing_rate(
        window, frame_length=N_FFT, hop_length=HOP_LENGTH)

    T = min(m.shape[1] for m in (mfcc, centroid, rolloff, contrast, zcr))
    frames = np.vstack([mfcc[:, :T], d1[:, :T], d2[:, :T],
                        centroid[:, :T], rolloff[:, :T], contrast[:, :T], zcr[:, :T]])
    feats = np.concatenate([frames.mean(axis=1), frames.std(axis=1)]).astype(np.float32)
    assert feats.shape[0] == N_FEATURES, feats.shape
    return np.nan_to_num(feats)


def windows_features(y, sr=SR):
    """Whole clip -> (starts, X, silent).
    starts: (n,) seconds; X: (n, 140) with zeros for silent rows; silent: (n,) bool."""
    starts, wins = make_windows(y, sr)
    X = np.zeros((len(wins), N_FEATURES), dtype=np.float32)
    silent = np.zeros(len(wins), dtype=bool)
    for i, w in enumerate(wins):
        silent[i] = is_silent(w)
        if not silent[i]:
            X[i] = extract_features(w, sr)
    return starts, X, silent


def clip_training_rows(path):
    """For training: path -> (X_nonsilent, starts_nonsilent). Same code path as the app."""
    y = load_audio(path)
    starts, X, silent = windows_features(y)
    return X[~silent], starts[~silent]
