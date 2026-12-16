"""
router.py — picks the right model(s) for each recording.

Models (same 140 features, same windows):
  v1.0  full-band ASVspoof. Very accurate on full-band audio and older TTS; misses modern Indian TTS (Gnani).
  v1.1  v1.0 data + MP3/phone copies + 7 kHz cut-off. Kept as a fallback if v1.2 is missing.
  v1.2  v1.1 recipe + 175 Gnani TTS fakes + 567 genuine Indian-English clips. Caught 98% of Gnani voices it
        never trained on with 1% false alarms on held-out Indian speech; 58% on a Gnani model it never saw.

Routing:
  band-limited or low-bitrate lossy  -> v1.2 alone
  full-band, good quality            -> v1.0 AND v1.2, combined:
        SUSPICIOUS   if v1.2 says SUSPICIOUS and v1.0 agrees or is unsure; or v1.2 flags MOST of the clip
                     (fully AI-made voice) even if v1.0 says GENUINE. v1.0 alone never decides SUSPICIOUS
        INCONCLUSIVE if v1.0 says GENUINE but v1.2 flags only a short stretch; or v1.0 says SUSPICIOUS but
                     v1.2 does not; or v1.0 is unsure
        GENUINE      if v1.0 says GENUINE and v1.2 does not say SUSPICIOUS
  Tested on 10 genuine + 10 spliced ASVspoof clips in 4 full-band formats: splices 10/10 SUSPICIOUS;
  genuine 7/10 GENUINE, 1/10 INCONCLUSIVE, 2/10 SUSPICIOUS.

--- original notes (v1.0 / v1.1 routing) ---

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
LOSSY_EXT = {".mp3", ".m4a", ".mp4", ".mov", ".ogg"}
BAND_LIMIT_HZ = 7000.0          # must match models/v1_1/features.py (BAND_LIMIT_HZ)
_SOS = butter(10, BAND_LIMIT_HZ, btype="low", fs=SR, output="sos")

DESCRIPTIONS = {
    "v1.0": "detailed model (v1.0), trained on full-band audio",
    "v1.1": "robust model (v1.1), trained with MP3 / phone / resampled audio and a 7 kHz cut-off",
    "v1.2": "modern-voice model (v1.2), trained with Gnani TTS fakes, Indian-English speech and MP3 / phone copies",
    "v1.0+v1.2": "detailed model (v1.0) checked against the modern-voice model (v1.2)",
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
    for v, d in (("v1.1", "v1_1"), ("v1.2", "v1_2")):
        if os.path.exists(os.path.join(models_dir, d, "model.pkl")):
            out[v] = load_model(os.path.join(models_dir, d))
    return out


def _robust(models):
    return "v1.2" if "v1.2" in models else ("v1.1" if "v1.1" in models else None)


def choose(y, models, ext="", kbps=None):
    """-> (version, top_band_db, reason). version is "v1.0", "v1.1", "v1.2" or "v1.0+v1.2"."""
    hf = top_band_db(y)
    robust = _robust(models)
    if robust is None:
        return "v1.0", hf, f"Only the detailed model (v1.0) is installed ({hf:.0f} dB at 7.5-8 kHz)."
    if hf < FULL_BAND_DB:
        return robust, hf, (f"Band-limited audio (almost nothing above 7.5 kHz, {hf:.0f} dB — typical of phone calls "
                            f"and heavy compression) → {DESCRIPTIONS[robust]}.")
    if ext in LOSSY_EXT and kbps is not None and kbps < LOW_BITRATE_KBPS:
        return robust, hf, (f"Low-bitrate {ext.lstrip('.').upper()} (about {kbps:.0f} kbps) — compression artifacts "
                            f"fool the detailed model → {DESCRIPTIONS[robust]}.")
    if "v1.2" in models:
        return "v1.0+v1.2", hf, (f"Full-band, good-quality audio ({hf:.0f} dB at 7.5-8 kHz) → "
                                 f"{DESCRIPTIONS['v1.0+v1.2']}.")
    return "v1.0", hf, f"Full-band, good-quality audio ({hf:.0f} dB at 7.5-8 kHz) → {DESCRIPTIONS['v1.0']}."


def combine(v0, v2, v2_fully=False):
    """Final verdict from v1.0 and v1.2 verdicts on full-band audio.
    v2_fully: v1.2 flagged most of the clip (its 'fully AI-generated' pattern)."""
    if v2 == "SUSPICIOUS":
        if v0 == "GENUINE" and not v2_fully:
            # v1.0 is confident it's genuine and v1.2 only flags a short stretch: v1.2's false alarms on
            # genuine studio speech look exactly like this (4/10 -> 1/10 on the team's ASVspoof test set)
            return "INCONCLUSIVE"
        return "SUSPICIOUS"
    if v0 == "SUSPICIOUS":
        # v1.0 alone never decides SUSPICIOUS: it was trained only on British studio speech and flags genuine
        # Indian phone/WhatsApp voices (team recordings: peak 0.98-0.99). It needs v1.2 to agree.
        return "INCONCLUSIVE"
    if v0 == "GENUINE":
        return "GENUINE"
    return "INCONCLUSIVE"


def analyse_routed(y, models, ext="", kbps=None):
    """y: 16 kHz mono from features.load_audio (v1.0 preprocessing). Returns a timeline.analyse()-style result
    plus model_version / top_band_db / routing_reason / opinions."""
    version, hf, reason = choose(y, models, ext, kbps)
    if version != "v1.0+v1.2":
        model, th = models[version]
        r = analyse(y if version == "v1.0" else band_limit(y), model, th)
        r["opinions"] = {version: {"verdict": r["verdict"], "peak": r["peak_probability"]}}
    else:
        r0 = analyse(y, *models["v1.0"])
        r2 = analyse(band_limit(y), *models["v1.2"])
        final = combine(r0["verdict"], r2["verdict"], "fully" in r2["reason"].lower())
        # timeline/segments from the model that drove the decision (v1.0 has the sharper timing)
        if r0["verdict"] == "SUSPICIOUS" and final == "SUSPICIOUS":
            r = r0
        elif r2["verdict"] == "SUSPICIOUS":
            r = r2
        else:
            r = r0
        r = dict(r)
        if final != r["verdict"]:
            if final == "INCONCLUSIVE" and r0["verdict"] == "SUSPICIOUS":
                r["reason"] = ("The two models disagree: the detailed model (trained on British studio speech) flagged "
                               "part of this recording, the modern-voice model did not confirm it. Manual review advised")
            elif final == "INCONCLUSIVE" and r2["verdict"] == "SUSPICIOUS":
                r["reason"] = ("The modern-voice model flagged a short stretch, but the detailed model found this "
                               "recording genuine. Manual review advised")
            elif final == "INCONCLUSIVE":
                r["reason"] = "Some windows look unusual; manual review advised"
            elif final == "GENUINE":
                r["reason"] = "No suspicious windows found by either model"
        r["verdict"] = final
        r["opinions"] = {"v1.0": {"verdict": r0["verdict"], "peak": r0["peak_probability"]},
                         "v1.2": {"verdict": r2["verdict"], "peak": r2["peak_probability"]}}
    r["model_version"] = version
    r["top_band_db"] = round(hf, 1)
    r["routing_reason"] = reason
    return r
