"""
features.py v1.2 — SHARED between Kaggle training and the web app (models/v1_2).
Same as v1.1 (everything above 7 kHz removed in prepare()), plus resampling with scipy "polyphase",
exactly like the app's src/features.py (soxr can be blocked on Windows and strips the top band).
v1.0 learned "energy at 7.5-8 kHz = genuine", so MP3 / phone / resampled audio looked fake.
"""
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt

SR = 16000
WIN_S = 1.0
HOP_S = 0.5
N_FFT = 512
HOP_LENGTH = 160
N_MELS = 40
N_MFCC = 20
CONTRAST_BANDS = 6
CONTRAST_FMIN = 100.0
SILENCE_DB = -35.0
MIN_SPEECH_FRACTION = 0.25
BAND_LIMIT_HZ = 7000.0
_SOS = butter(10, BAND_LIMIT_HZ, btype="low", fs=SR, output="sos")

ALLOWED_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
MIN_DURATION_S = 2.0
MAX_DURATION_S = 30.0

FEATURE_CONFIG = dict(
    SR=SR, WIN_S=WIN_S, HOP_S=HOP_S, N_FFT=N_FFT, HOP_LENGTH=HOP_LENGTH,
    N_MELS=N_MELS, N_MFCC=N_MFCC, CONTRAST_BANDS=CONTRAST_BANDS,
    CONTRAST_FMIN=CONTRAST_FMIN, SILENCE_DB=SILENCE_DB,
    MIN_SPEECH_FRACTION=MIN_SPEECH_FRACTION, BAND_LIMIT_HZ=BAND_LIMIT_HZ, RES_TYPE="polyphase", VERSION="1.2",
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


def peak_normalize(y):
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y / peak * 0.95).astype(np.float32) if peak > 1e-6 else y.astype(np.float32)


def prepare(y):
    """Band-limit + peak-normalise. Use on ANY 16 kHz signal before windows_features."""
    if len(y) > 64:
        y = sosfiltfilt(_SOS, y).astype(np.float32)
    return peak_normalize(y)


def load_audio(path, sr=SR):
    """Any supported file -> 16 kHz mono, band-limited, normalised. No silence trimming."""
    y, _ = librosa.load(path, sr=sr, mono=True, res_type="polyphase")
    return prepare(y)


def make_windows(y, sr=SR, win_s=WIN_S, hop_s=HOP_S):
    wl, hl = int(win_s * sr), int(hop_s * sr)
    if len(y) < wl:
        return np.array([]), []
    starts = list(range(0, len(y) - wl + 1, hl))
    if len(y) - (starts[-1] + wl) > hl // 2:
        starts.append(len(y) - wl)
    return np.array(starts) / sr, [y[s:s + wl] for s in starts]


def is_silent(window):
    rms = librosa.feature.rms(y=window, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    db = 20 * np.log10(rms + 1e-10)
    return float(np.mean(db > SILENCE_DB)) < MIN_SPEECH_FRACTION


def extract_features(window, sr=SR):
    S = np.abs(librosa.stft(window, n_fft=N_FFT, hop_length=HOP_LENGTH))
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=N_MELS)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    d1 = librosa.feature.delta(mfcc, order=1)
    d2 = librosa.feature.delta(mfcc, order=2)
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=CONTRAST_BANDS, fmin=CONTRAST_FMIN)
    zcr = librosa.feature.zero_crossing_rate(window, frame_length=N_FFT, hop_length=HOP_LENGTH)
    T = min(m.shape[1] for m in (mfcc, centroid, rolloff, contrast, zcr))
    frames = np.vstack([mfcc[:, :T], d1[:, :T], d2[:, :T],
                        centroid[:, :T], rolloff[:, :T], contrast[:, :T], zcr[:, :T]])
    feats = np.concatenate([frames.mean(axis=1), frames.std(axis=1)]).astype(np.float32)
    assert feats.shape[0] == N_FEATURES, feats.shape
    return np.nan_to_num(feats)


def windows_features(y, sr=SR):
    starts, wins = make_windows(y, sr)
    X = np.zeros((len(wins), N_FEATURES), dtype=np.float32)
    silent = np.zeros(len(wins), dtype=bool)
    for i, w in enumerate(wins):
        silent[i] = is_silent(w)
        if not silent[i]:
            X[i] = extract_features(w, sr)
    return starts, X, silent


def clip_training_rows(path):
    y = load_audio(path)
    starts, X, silent = windows_features(y)
    return X[~silent], starts[~silent]
