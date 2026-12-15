"""
timeline.py — scores every window, smooths, finds suspicious segments, decides verdict.

Used by: the Kaggle notebook (evaluation), evaluate.py, and app.py.

App usage (Person C):
    from src.timeline import load_model, analyse_file
    model, thresholds = load_model("models")          # cache this with @st.cache_resource
    result = analyse_file("upload.wav", model, thresholds)
    result["verdict"], result["confidence"], result["segments"], result["times"], result["smoothed"]

Quick test from the terminal:
    python src/timeline.py path/to/clip.wav
"""
import json
import os
import sys

import numpy as np

try:
    from features import (load_audio, windows_features, SR, WIN_S, HOP_S,
                          MIN_DURATION_S, MAX_DURATION_S)
except ImportError:  # imported as src.timeline from the project root
    from src.features import (load_audio, windows_features, SR, WIN_S, HOP_S,
                              MIN_DURATION_S, MAX_DURATION_S)

# Overwritten by models/thresholds.json (tuned on validation data in the notebook).
DEFAULT_THRESHOLDS = {
    "flag": 0.65,           # smoothed window score above this = suspicious window
    "review": 0.50,         # any window above this (but no segment) = INCONCLUSIVE
    "full_fraction": 0.70,  # more than this share of windows flagged = fully AI-generated
    "min_windows": 2,       # fewer scored windows than this = INCONCLUSIVE
    "smooth_k": 3,          # median filter size (windows)
}


# ---------------------------------------------------------------- model I/O
def load_model(models_dir="models"):
    import joblib
    model = joblib.load(os.path.join(models_dir, "model.pkl"))
    thresholds = dict(DEFAULT_THRESHOLDS)
    tpath = os.path.join(models_dir, "thresholds.json")
    if os.path.exists(tpath):
        with open(tpath) as f:
            thresholds.update(json.load(f))
    return model, thresholds


# ---------------------------------------------------------------- scoring
def score_windows(model, y):
    """-> starts, raw scores (NaN for silent windows), silent mask."""
    starts, X, silent = windows_features(y)
    raw = np.full(len(starts), np.nan)
    if (~silent).any():
        raw[~silent] = model.predict_proba(X[~silent])[:, 1]
    return starts, raw, silent


def smooth(raw, k=3):
    """NaN-aware median filter: removes lone spikes, keeps silent windows as NaN."""
    out = np.full_like(raw, np.nan)
    h = k // 2
    for i in range(len(raw)):
        if np.isnan(raw[i]):
            continue
        nb = raw[max(0, i - h): i + h + 1]
        out[i] = np.nanmedian(nb)
    return out


def find_segments(starts, smoothed, flag, duration, win_s=WIN_S, hop_s=HOP_S):
    """Group neighbouring flagged windows into (start_s, end_s, peak_score) segments.
    Each window 'owns' its central hop_s: [start + (win-hop)/2, start + (win+hop)/2].
    That keeps timestamps within about +/-0.25-0.5 s."""
    flagged = np.nan_to_num(smoothed, nan=0.0) > flag
    segs, i, n = [], 0, len(flagged)
    pad = (win_s - hop_s) / 2
    while i < n:
        if not flagged[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flagged[j + 1]:
            j += 1
        s = 0.0 if i == 0 else starts[i] + pad
        e = duration if j == n - 1 else starts[j] + win_s - pad
        segs.append((round(float(s), 2), round(float(e), 2),
                     round(float(np.nanmax(smoothed[i:j + 1])), 3)))
        i = j + 1
    return segs


def decide(smoothed, segments, th):
    """Verdict logic from the plan (section 7)."""
    scored = smoothed[~np.isnan(smoothed)]
    if len(scored) < th["min_windows"]:
        return "INCONCLUSIVE", "Not enough speech to analyse", None
    frac = float(np.mean(scored > th["flag"]))
    peak = float(scored.max())
    if frac > th["full_fraction"]:
        conf = float(np.mean(scored[scored > th["flag"]]))
        return "SUSPICIOUS", "Most likely fully AI-generated", conf
    if segments:
        conf = float(max(s[2] for s in segments))
        where = ", ".join(f"{s[0]:.1f}s-{s[1]:.1f}s" for s in segments)
        return "SUSPICIOUS", f"Most likely partial edit at {where}", conf
    if peak > th["review"]:
        return "INCONCLUSIVE", "Some windows look unusual; manual review advised", peak
    return "GENUINE", "No suspicious windows found", 1.0 - peak


def analyse(y, model, thresholds=None):
    """Full analysis of an already-loaded 16 kHz signal."""
    th = dict(DEFAULT_THRESHOLDS, **(thresholds or {}))
    duration = len(y) / SR
    starts, raw, silent = score_windows(model, y)
    sm = smooth(raw, int(th["smooth_k"]))
    segments = find_segments(starts, sm, th["flag"], duration)

    if duration < MIN_DURATION_S:
        verdict, reason, conf = "INCONCLUSIVE", f"Clip shorter than {MIN_DURATION_S:.0f} s", None
    else:
        verdict, reason, conf = decide(sm, segments, th)

    scored = raw[~np.isnan(raw)]
    return {
        "verdict": verdict,
        "reason": reason,
        "confidence": None if conf is None else round(conf, 3),  # how sure of THIS verdict
        "fake_probability": None if len(scored) == 0 else round(float(np.mean(scored)), 3),
        "peak_probability": None if len(scored) == 0 else round(float(np.nanmax(sm)), 3),
        "segments": segments,                     # [(start_s, end_s, peak), ...]
        "times": [round(float(t), 2) for t in starts],   # window start times
        "raw": [None if np.isnan(v) else round(float(v), 3) for v in raw],
        "smoothed": [None if np.isnan(v) else round(float(v), 3) for v in sm],
        "silent": silent.tolist(),
        "duration": round(duration, 2),
        "too_long": duration > MAX_DURATION_S,
        "thresholds": th,
    }


def analyse_file(path, model, thresholds=None):
    return analyse(load_audio(path), model, thresholds)


# ---------------------------------------------------------------- CLI
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python src/timeline.py clip.wav [models_dir]")
        sys.exit(1)
    m, th = load_model(sys.argv[2] if len(sys.argv) > 2 else "models")
    r = analyse_file(sys.argv[1], m, th)
    print(f"VERDICT: {r['verdict']}  ({r['reason']})  confidence={r['confidence']}")
    print(f"duration {r['duration']} s, mean fake prob {r['fake_probability']}")
    print("time  " + " ".join(f"{t:4.1f}" for t in r["times"]))
    print("score " + " ".join("  --" if v is None else f"{v:4.2f}" for v in r["smoothed"]))
    for s in r["segments"]:
        print(f"  suspicious {s[0]:.1f} s - {s[1]:.1f} s (peak {s[2]:.2f})")
