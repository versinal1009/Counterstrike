"""
tests.py — acoustic tests 1–8 + root cause (plan sections 8 and 9).

RULE: the ML model decides the verdict. These tests only EXPLAIN it.
Exception: test 2 (quality) can force INCONCLUSIVE when the audio is unusable.

Every test returns a dict the frontend understands:
    {"id": "pitch", "name": "Pitch naturalness", "status": "pass" | "flag" | "info",
     "detail": "plain-English reason", "value": <number or None>}

The numeric limits below (LIMITS) are heuristics. Check them on test_samples/
with:   python src/tests.py test_samples/splices/*.wav
and adjust if genuine clips get flagged.
"""
import os
import sys

import numpy as np
import librosa

try:
    from features import (SR, N_FFT, HOP_LENGTH, ALLOWED_EXT, MIN_DURATION_S,
                          MAX_DURATION_S, SILENCE_DB)
except ImportError:
    from src.features import (SR, N_FFT, HOP_LENGTH, ALLOWED_EXT, MIN_DURATION_S,
                              MAX_DURATION_S, SILENCE_DB)

FRAME_S = HOP_LENGTH / SR   # 10 ms

LIMITS = {
    "min_speech_fraction": 0.20,   # quality: less speech than this -> INCONCLUSIVE
    "min_dynamic_db": 15.0,        # quality: loud-vs-quiet frame gap below this = too noisy
    "max_clip_fraction": 0.01,     # quality: more clipped samples than this = distorted
    "hf_drop_db": 6.0,             # high-freq: segment has this much less >7 kHz energy than the rest
    "hf_abs_db": -50.0,            # high-freq: whole clip >7 kHz energy below this vs 1-4 kHz = cut off
    "texture_drop_db": 2.5,        # texture: segment spectral contrast lower than rest by this
    "pitch_min_cv": 0.06,          # pitch: f0 variation (std/mean) below this = too steady
    "pitch_min_jitter": 0.004,     # pitch: frame-to-frame f0 change below this = too smooth
    "pause_min_s": 0.15,           # breathing: silence at least this long counts as a pause
    "pause_regular_cv": 0.15,      # breathing: gaps between pauses this regular = robotic
    "no_pause_after_s": 5.0,       # breathing: clip longer than this with no pause = flag
    "transition_ratio": 0.75,      # transitions: segment delta-MFCC < this x rest = too smooth
    "splice_jump_db": 12.0,        # splice: pause noise level jumps at least this much at a segment edge
}


def _test(tid, name, status, detail, value=None):
    return {"id": tid, "name": name, "status": status, "detail": detail,
            "value": None if value is None else round(float(value), 4)}


def _frame_db(y):
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    return 20 * np.log10(rms + 1e-10)


def _seg_mask(n_frames, segments):
    """Boolean mask over 10 ms frames: True inside any flagged segment."""
    m = np.zeros(n_frames, dtype=bool)
    for s in segments:
        a, b = int(s[0] / FRAME_S), int(s[1] / FRAME_S)
        m[max(0, a):min(n_frames, b)] = True
    return m


def _fmt_segs(segments):
    return ", ".join(f"{s[0]:.1f}–{s[1]:.1f} s" for s in segments)


# ---------------------------------------------------------------- 1. file check
def file_info(path, original_name=None):
    """Original format details, read BEFORE conversion. Never raises."""
    name = original_name or os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    info = {"name": name, "ext": ext.lstrip(".").upper(), "sr": None, "channels": None}
    try:
        import soundfile as sf
        i = sf.info(path)
        info.update(sr=i.samplerate, channels=i.channels)
    except Exception:
        try:  # mp3 / m4a via ffmpeg
            y, sr = librosa.load(path, sr=None, mono=False, duration=1.0)
            info.update(sr=sr, channels=1 if y.ndim == 1 else y.shape[0])
        except Exception:
            pass
    return info


def test_file(info, duration):
    parts = [info["ext"] or "?"]
    if info["sr"]:
        parts.append(f"{info['sr'] / 1000:.1f} kHz")
    if info["channels"]:
        parts.append("mono" if info["channels"] == 1 else "stereo")
    orig = ", ".join(parts)
    if ("." + info["ext"].lower()) not in ALLOWED_EXT:
        return _test("file", "File check", "flag", f"Unsupported format ({info['ext']}).")
    if duration < MIN_DURATION_S:
        return _test("file", "File check", "flag",
                     f"{orig} → WAV 16 kHz mono, only {duration:.2f} s (need {MIN_DURATION_S:.0f} s).", duration)
    note = ""
    if duration > MAX_DURATION_S:
        note = f" Longer than {MAX_DURATION_S:.0f} s, so only the first {MAX_DURATION_S:.0f} s were analysed."
    if info["sr"] and info["sr"] < 16000:
        note += f" Original sample rate is low ({info['sr']} Hz), so high frequencies were never recorded."
    return _test("file", "File check", "pass" if not note else "info",
                 f"{orig} → WAV 16 kHz mono, {duration:.1f} s.{note}", duration)


# ---------------------------------------------------------------- 2. quality check
def test_quality(y, silent_mask):
    """Returns (test, usable). usable=False forces INCONCLUSIVE."""
    db = _frame_db(y)
    speech_frac = float(np.mean(~np.asarray(silent_mask))) if len(silent_mask) else 0.0
    dynamic = float(np.percentile(db, 90) - np.percentile(db, 10))
    clipped = float(np.mean(np.abs(y) > 0.94))  # after peak-normalising to 0.95
    problems = []
    if speech_frac < LIMITS["min_speech_fraction"]:
        problems.append(f"very little speech ({speech_frac:.0%} of windows)")
    if dynamic < LIMITS["min_dynamic_db"]:
        problems.append(f"heavy background noise (only {dynamic:.0f} dB between speech and background)")
    if clipped > LIMITS["max_clip_fraction"]:
        problems.append(f"distorted / clipped audio ({clipped:.1%} of samples)")
    if problems:
        return _test("quality", "Quality check", "flag",
                     "Not reliable: " + "; ".join(problems) + ".", dynamic), False
    return _test("quality", "Quality check", "pass",
                 f"Clean enough: {speech_frac:.0%} of windows contain speech, "
                 f"{dynamic:.0f} dB speech-to-background range.", dynamic), True


# ---------------------------------------------------------------- spectra helpers
def _band_db(S, freqs, lo, hi):
    band = S[(freqs >= lo) & (freqs < hi)]
    return 10 * np.log10(np.mean(band ** 2, axis=0) + 1e-12)


# ---------------------------------------------------------------- 3. high frequencies (6-7 kHz band)
def test_high_freq(y, segments, speech_frames):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    hf = _band_db(S, freqs, 6000, 7000) - _band_db(S, freqs, 1000, 4000)  # 6-7 kHz: still present after v1.1 band-limit
    n = min(len(hf), len(speech_frames))
    hf, sp = hf[:n], speech_frames[:n]
    seg = _seg_mask(n, segments)
    inside, outside = sp & seg, sp & ~seg
    if segments and inside.sum() > 20 and outside.sum() > 20:
        drop = float(np.median(hf[outside]) - np.median(hf[inside]))
        if drop > LIMITS["hf_drop_db"]:
            return _test("highfreq", "High frequencies", "flag",
                         f"Energy at 6–7 kHz is {drop:.0f} dB lower in {_fmt_segs(segments)} than in the rest of the clip.", drop)
        return _test("highfreq", "High frequencies", "pass",
                     f"Energy at 6–7 kHz is similar inside and outside the flagged part ({drop:+.0f} dB).", drop)
    level = float(np.median(hf[sp])) if sp.any() else float(np.median(hf))
    if level < LIMITS["hf_abs_db"]:
        return _test("highfreq", "High frequencies", "flag",
                     f"Almost no energy at 6–7 kHz ({level:.0f} dB vs mid frequencies) — a sharp cut-off.", level)
    return _test("highfreq", "High frequencies", "pass",
                 f"Normal energy at 6–7 kHz ({level:.0f} dB vs mid frequencies).", level)


# ---------------------------------------------------------------- 4. spectral texture
def test_texture(y, segments, speech_frames):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    contrast = librosa.feature.spectral_contrast(S=S, sr=SR, n_bands=6, fmin=100.0).mean(axis=0)
    n = min(len(contrast), len(speech_frames))
    c, sp = contrast[:n], speech_frames[:n]
    seg = _seg_mask(n, segments)
    inside, outside = sp & seg, sp & ~seg
    if segments and inside.sum() > 20 and outside.sum() > 20:
        drop = float(np.mean(c[outside]) - np.mean(c[inside]))
        if drop > LIMITS["texture_drop_db"]:
            return _test("texture", "Spectral texture", "flag",
                         f"Spectrum is flatter (less peak-to-valley contrast) in {_fmt_segs(segments)}: {drop:.1f} dB lower.", drop)
        return _test("texture", "Spectral texture", "pass",
                     f"Peak-to-valley contrast is similar inside and outside the flagged part ({drop:+.1f} dB).", drop)
    v = float(np.mean(c[sp])) if sp.any() else float(np.mean(c))
    return _test("texture", "Spectral texture", "info",
                 f"Average spectral contrast {v:.1f} dB (no flagged part to compare against).", v)


# ---------------------------------------------------------------- 5. pitch
def _pitch_stats(f0):
    f0 = f0[np.isfinite(f0)]
    if len(f0) < 30:
        return None, None
    cv = float(np.std(f0) / np.mean(f0))
    rel = np.abs(np.diff(f0)) / f0[:-1]
    rel = rel[rel < 0.2]  # ignore octave jumps / tracking errors
    jitter = float(np.mean(rel)) if len(rel) else None
    return cv, jitter


def test_pitch(y, segments, speech_frames):
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=HOP_LENGTH)
    n = min(len(f0), len(speech_frames))
    f0 = np.where(speech_frames[:n], f0[:n], np.nan)
    seg = _seg_mask(n, segments)
    where = "in the flagged part" if segments else "across the clip"
    target = np.where(seg, f0, np.nan) if segments else f0
    cv, jitter = _pitch_stats(target)
    if cv is None:
        return _test("pitch", "Pitch naturalness", "info", "Not enough voiced speech to measure pitch.")
    steady = cv < LIMITS["pitch_min_cv"] or (jitter is not None and jitter < LIMITS["pitch_min_jitter"])
    j = f", micro-variation {jitter * 100:.2f}%" if jitter is not None else ""
    if steady:
        return _test("pitch", "Pitch naturalness", "flag",
                     f"Pitch is unusually steady {where} (variation {cv:.0%}{j}). Human voices wobble more.", cv)
    return _test("pitch", "Pitch naturalness", "pass",
                 f"Pitch varies naturally {where} (variation {cv:.0%}{j}).", cv)


# ---------------------------------------------------------------- 6. breathing & pauses
def _pauses(speech_frames):
    """List of (start_s, end_s) silent runs >= pause_min_s, inside the speech (not leading/trailing)."""
    sp = speech_frames
    idx = np.flatnonzero(sp)
    if len(idx) == 0:
        return []
    sp = sp[idx[0]: idx[-1] + 1]
    off = idx[0]
    out, i = [], 0
    while i < len(sp):
        if sp[i]:
            i += 1
            continue
        j = i
        while j < len(sp) and not sp[j]:
            j += 1
        if (j - i) * FRAME_S >= LIMITS["pause_min_s"]:
            out.append(((i + off) * FRAME_S, (j + off) * FRAME_S))
        i = j
    return out


def test_breathing(speech_frames, duration):
    p = _pauses(speech_frames)
    if not p:
        if duration > LIMITS["no_pause_after_s"]:
            return _test("breath", "Breathing and pauses", "flag",
                         f"No pauses or breaths in {duration:.1f} s of speech. People need to breathe.", 0)
        return _test("breath", "Breathing and pauses", "info",
                     "No pauses found, but the clip is short, so this is normal.", 0)
    if len(p) >= 3:
        mids = np.array([(a + b) / 2 for a, b in p])
        gaps = np.diff(mids)
        cv = float(np.std(gaps) / np.mean(gaps))
        if cv < LIMITS["pause_regular_cv"]:
            return _test("breath", "Breathing and pauses", "flag",
                         f"{len(p)} pauses, spaced almost evenly (variation {cv:.0%}). Natural pauses are irregular.", cv)
    return _test("breath", "Breathing and pauses", "pass",
                 f"{len(p)} natural pause{'s' if len(p) != 1 else ''} found "
                 f"(e.g. {p[0][0]:.1f}–{p[0][1]:.1f} s).", len(p))


# ---------------------------------------------------------------- 7. transitions
def test_transitions(y, segments, speech_frames):
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=40)
    d = np.abs(librosa.feature.delta(mfcc)).mean(axis=0)
    n = min(len(d), len(speech_frames))
    d, sp = d[:n], speech_frames[:n]
    seg = _seg_mask(n, segments)
    inside, outside = sp & seg, sp & ~seg
    if segments and inside.sum() > 20 and outside.sum() > 20:
        ratio = float(np.mean(d[inside]) / (np.mean(d[outside]) + 1e-9))
        if ratio < LIMITS["transition_ratio"]:
            return _test("transition", "Transitions", "flag",
                         f"Sound changes {1 - ratio:.0%} more smoothly in {_fmt_segs(segments)} than elsewhere.", ratio)
        return _test("transition", "Transitions", "pass",
                     f"Sound changes at a similar rate inside and outside the flagged part (×{ratio:.2f}).", ratio)
    v = float(np.mean(d[sp])) if sp.any() else float(np.mean(d))
    return _test("transition", "Transitions", "info",
                 f"Average rate of change {v:.2f} (no flagged part to compare against).", v)


# ---------------------------------------------------------------- 8. splice check
def _noise_floor(db, a, b):
    """Median level of the NON-speech frames in [a, b) (10 ms frames). Ignores digital silence."""
    x = db[max(0, a):b]
    x = x[(x <= SILENCE_DB) & (x > -100)]
    return float(np.median(x)) if len(x) >= 8 else np.nan


def _floor_jump(db, t, side=150):
    k = int(t / FRAME_S)
    return abs(_noise_floor(db, k - side, k) - _noise_floor(db, k, k + side))


def test_splice(y, segments, duration):
    """Background-noise level in the pauses 1.5 s before vs after a point.
    Only judged at the edges of ML-flagged segments, compared with the clip's normal variation.
    NOTE: weak on ASVspoof (fake and genuine share clean backgrounds); stronger on real recordings."""
    db = _frame_db(y)
    pts = np.arange(0.5, duration - 0.5, 0.25)
    base = np.array([_floor_jump(db, t) for t in pts]) if len(pts) else np.array([])
    typical = float(np.nanmedian(base)) if np.isfinite(base).any() else np.nan
    if not segments:
        if not np.isfinite(typical):
            return _test("splice", "Splice check", "info", "Not enough pauses to measure background noise.")
        return _test("splice", "Splice check", "pass",
                     f"No flagged part; background noise varies normally (typical change {typical:.0f} dB).", typical)
    edges = [e for s in segments for e in (s[0], s[1]) if 0.5 < e < duration - 0.5]
    jumps = [(e, _floor_jump(db, e)) for e in edges]
    jumps = [(e, j) for e, j in jumps if np.isfinite(j)]
    if not jumps:
        return _test("splice", "Splice check", "info",
                     "Not enough pauses near the flagged part to compare background noise.")
    e, j = max(jumps, key=lambda x: x[1])
    limit = max(LIMITS["splice_jump_db"], 2 * typical if np.isfinite(typical) else 0)
    if j > limit:
        return _test("splice", "Splice check", "flag",
                     f"Background noise jumps by {j:.0f} dB at {e:.1f} s, the edge of the flagged part "
                     f"(normal variation here is about {typical:.0f} dB).", j)
    return _test("splice", "Splice check", "pass",
                 f"No unusual background-noise jump at the edges of the flagged part "
                 f"(largest {j:.0f} dB at {e:.1f} s).", j)


# ---------------------------------------------------------------- 9. ML classifier
def test_ml(result):
    peak = result.get("peak_probability")
    if peak is None:
        return _test("ml", "ML classifier", "info", "No speech windows could be scored.")
    flag = result["thresholds"]["flag"]
    status = "flag" if result["segments"] or peak > flag else "pass"
    where = f" in {_fmt_segs(result['segments'])}" if result["segments"] else ""
    return _test("ml", "ML classifier", status,
                 f"Peak synthetic likelihood {peak:.2f}{where} (line is {flag:.2f}). This test decides the verdict.", peak)


# ---------------------------------------------------------------- run all
def run_all(y, result, info):
    """y: 16 kHz mono (as analysed). result: timeline.analyse(...) output. info: file_info(...)."""
    segments = [tuple(s) for s in result["segments"]]
    db = _frame_db(y)
    speech_frames = db > SILENCE_DB
    quality, usable = test_quality(y, result["silent"])
    tests = [
        test_file(info, result["duration"]),
        quality,
        test_high_freq(y, segments, speech_frames),
        test_texture(y, segments, speech_frames),
        test_pitch(y, segments, speech_frames),
        test_breathing(speech_frames, result["duration"]),
        test_transitions(y, segments, speech_frames),
        test_splice(y, segments, result["duration"]),
        test_ml(result),
    ]
    return tests, usable


# ---------------------------------------------------------------- root cause (section 9)
def root_cause(verdict, reason, tests):
    f = {t["id"]: t["status"] == "flag" for t in tests}
    if verdict == "GENUINE":
        return {"label": "No signs of manipulation",
                "explanation": "Low synthetic scores across the whole clip and the supporting tests pass."}
    if verdict == "INCONCLUSIVE":
        why = "the audio quality is too poor" if f.get("quality") else "the evidence is weak either way"
        return {"label": "Not enough evidence either way",
                "explanation": f"We can't call this one because {why}. Manual review advised."}
    if "fully" in reason.lower():
        if f.get("breath") or f.get("pitch"):
            return {"label": "Most likely fully AI-generated (text-to-speech)",
                    "explanation": "Almost the whole clip scores as synthetic, and the speech lacks natural "
                                   "breathing or pitch wobble — typical of text-to-speech."}
        return {"label": "Most likely voice cloning / conversion",
                "explanation": "Almost the whole clip scores as synthetic, but rhythm and pauses sound natural — "
                               "typical of a real speaker's performance converted into another voice."}
    expl = "Most of the clip scores as genuine, but one stretch scores as synthetic."
    if f.get("splice"):
        expl += " The background noise also jumps near that stretch, which is what a cut-and-paste looks like."
    return {"label": "Most likely partial edit (spliced audio)", "explanation": expl}


# ---------------------------------------------------------------- CLI: check limits on your samples
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from timeline import load_model, analyse
    from features import load_audio
    models = os.environ.get("MODELS_DIR", "models")
    m, th = load_model(models)
    for p in sys.argv[1:]:
        y = load_audio(p)
        r = analyse(y, m, th)
        tests, ok = run_all(y, r, file_info(p))
        rc = root_cause(r["verdict"], r["reason"], tests)
        print(f"\n{os.path.basename(p)}: {r['verdict']} — {r['reason']}  [{rc['label']}]")
        for t in tests:
            mark = {"pass": "OK  ", "flag": "FLAG", "info": "info"}[t["status"]]
            print(f"  {mark} {t['name']:<22} {t['detail']}")
