"""
router.py — picks the right model for each recording.

Two models, same 140 features, same windows:
  v1.0  trained on full-band 16 kHz audio. Very accurate when the 7.5–8 kHz band is present.
        Wrongly calls genuine speech fake when that band is missing (phone calls, low-bitrate MP3).
  v1.1  everything above 7 kHz removed in training and at prediction time + trained on MP3/phone/
        resampled copies. Less sharp, but behaves the same whatever the format.

Rule (tested on 10 genuine + 10 spliced + 10 fake clips in 8 formats):
  1. energy at 7.4-7.9 kHz vs 1-3.5 kHz on speech frames < -40 dB  -> band-limited -> v1.1
     (full-band formats measured -31 dB or higher; phone / 16 kHz MP3 -49 dB or lower)
  2. lossy file (mp3/m4a/mp4/ogg) under 96 kbps                      -> v1.1
     (v1.0 flagged 7/10 genuine 64 kbps and 9/10 32 kbps MP3s; v1.1 flagged 0/10, still caught 7-8/10 splices)
  3. otherwise                                                        -> v1.0
"""
import os

import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt

try:
    from features import SR, N_FFT, HOP_LENGTH, peak_normalize
    from timeline import load_model, analyse
except ImportError:
    from src.features import SR, N_FFT, HOP_LENGTH, peak_normalize
    from src.timeline import load_model, analyse

FULL_BAND_DB = -40.0
LOW_BITRATE_KBPS = 96
LOSSY_EXT = {".mp3", ".m4a", ".mp4", ".ogg"}
BAND_LIMIT_HZ = 7000.0          # must match models/v1_1/features.py (BAND_LIMIT_HZ)
_SOS = butter(10, BAND_LIMIT_HZ, btype="low", fs=SR, output="sos")

DESCRIPTIONS = {
    "v1.0": "detailed model (v1.0), trained on full-band audio",
    "v1.1": "robust model (v1.1), trained with MP3 / phone / resampled audio and a 7 kHz cut-off",
}


def top_band_db(y):
    """Energy at 7.4-7.9 kHz relative to 1-3.5 kHz, on frames within 35 dB of the loudest frame."""
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)) ** 2
    fr = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    frame_db = 10 * np.log10(S.sum(axis=0) + 1e-12)
    speech = frame_db > frame_db.max() - 35
    if speech.sum() < 5:
        speech = np.ones_like(speech)
    hi = S[(fr >= 7400) & (fr < 7900)][:, speech].mean()
    mid = S[(fr >= 1000) & (fr < 3500)][:, speech].mean()
    return float(10 * np.log10(hi / (mid + 1e-20) + 1e-15))


def band_limit(y):
    """v1.1 preprocessing on a 16 kHz signal (same as models/v1_1/features.py prepare())."""
    if len(y) > 64:
        y = sosfiltfilt(_SOS, y).astype(np.float32)
    return peak_normalize(y)


def load_models(models_dir):
    """-> {"v1.0": (model, thresholds), "v1.1": (model, thresholds)} (v1.1 optional)."""
    out = {"v1.0": load_model(os.path.join(models_dir, "v1_0"))}
    if os.path.exists(os.path.join(models_dir, "v1_1", "model.pkl")):
        out["v1.1"] = load_model(os.path.join(models_dir, "v1_1"))
    return out


def choose(y, models, ext="", kbps=None):
    """-> (version, top_band_db, reason)"""
    hf = top_band_db(y)
    if "v1.1" not in models:
        return "v1.0", hf, f"Only the detailed model (v1.0) is installed ({hf:.0f} dB at 7.5-8 kHz)."
    if hf < FULL_BAND_DB:
        return "v1.1", hf, (f"Band-limited audio (almost nothing above 7.5 kHz, {hf:.0f} dB — typical of phone calls "
                            f"and heavy compression) → {DESCRIPTIONS['v1.1']}.")
    if ext in LOSSY_EXT and kbps is not None and kbps < LOW_BITRATE_KBPS:
        return "v1.1", hf, (f"Low-bitrate {ext.lstrip('.').upper()} (about {kbps:.0f} kbps) — compression artifacts "
                            f"fool the detailed model → {DESCRIPTIONS['v1.1']}.")
    return "v1.0", hf, f"Full-band, good-quality audio ({hf:.0f} dB at 7.5-8 kHz) → {DESCRIPTIONS['v1.0']}."


def analyse_routed(y, models, ext="", kbps=None):
    """y: 16 kHz mono from features.load_audio (v1.0 preprocessing). Returns timeline.analyse() output
    plus model_version / top_band_db / routing_reason."""
    version, hf, reason = choose(y, models, ext, kbps)
    model, th = models[version]
    y_used = y if version == "v1.0" else band_limit(y)
    r = analyse(y_used, model, th)
    r["model_version"] = version
    r["top_band_db"] = round(hf, 1)
    r["routing_reason"] = reason
    return r
