"""
api.py — FastAPI backend for the AWAAZ frontend (plan section 11, Option B).

Run (from the project root):
    py -3.11 -m pip install -r requirements.txt
    py -3.11 -m uvicorn api:app --port 8000
Then open http://localhost:8000 (the same server serves frontend/index.html).

Two models (see src/router.py): full-band audio -> v1.0, band-limited audio (phone, low-bitrate MP3) -> v1.1.

Endpoints the frontend calls:
    POST /analyze            multipart/form-data, field "file"  -> result JSON
    GET  /model-info         -> metrics for the "About the model" tab
    GET  /report/{id}.pdf    -> PDF case report for a result (kept in memory, no audio stored)
    GET  /health             -> {"ok": true}
"""
import json
import os
import sys
import tempfile

# librosa uses numba, which caches compiled code. On Vercel only /tmp is writable.
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba_cache"))
import uuid
from collections import OrderedDict

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from features import ALLOWED_EXT, MAX_DURATION_S, SR, load_audio  # noqa: E402
from timeline import analyse  # noqa: E402
from router import load_models, analyse_routed  # noqa: E402
from tests import file_info, root_cause, run_all  # noqa: E402
from report import build_pdf  # noqa: E402

MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(ROOT, "models"))
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
# 100 MB (videos are big). Note: Vercel itself stops uploads above 20 MiB (with VERCEL_SUPPORT_LARGE_REQUEST_BODY=1).
MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "100")) * 1024 * 1024

app = FastAPI(title="Deepfake voice detector")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODELS = load_models(MODELS_DIR)          # {"v1.0": (model, thresholds), "v1.1": ...}, loaded once
META = {}
for _v, _d in (("v1.0", "v1_0"), ("v1.1", "v1_1"), ("v1.2", "v1_2")):
    _p = os.path.join(MODELS_DIR, _d, "model_meta.json")
    if os.path.exists(_p):
        with open(_p) as fh:
            META[_v] = json.load(fh)
print("Models loaded:", ", ".join(MODELS), flush=True)

REPORTS = OrderedDict()   # id -> result (no audio). Last 50 only.


def _build_result(y, r, tests, usable, info):
    """Turn timeline.analyse() output into the shape index.html expects (see normalise())."""
    verdict, reason = r["verdict"], r["reason"]
    if not usable and verdict != "INCONCLUSIVE":
        verdict, reason = "INCONCLUSIVE", "Audio quality too poor for a reliable result"
    for t in tests:                      # say which model looked at it, and why
        if t["id"] == "file":
            t["detail"] += " " + r["routing_reason"]
        if t["id"] == "ml":
            t["name"] = f"ML classifier ({r['model_version']})"
            ops = r.get("opinions", {})
            if len(ops) > 1:
                t["detail"] += " Model opinions: " + "; ".join(
                    f"{v} {o['verdict'].lower()} (peak {(o['peak'] or 0):.2f})" for v, o in ops.items()) + "."
                if r["verdict"] == "SUSPICIOUS":
                    t["status"] = "flag"
    rc = root_cause(verdict, reason, tests)
    timeline = [{"start": t, "end": round(t + 1.0, 2), "score": s, "raw": raw}
                for t, s, raw in zip(r["times"], r["smoothed"], r["raw"])]
    segments = [{"start": s[0], "end": s[1], "peak": s[2]} for s in r["segments"]]
    orig = info["ext"]
    if info["sr"]:
        orig += f", {info['sr'] / 1000:.1f} kHz"
    if info["channels"]:
        orig += ", mono" if info["channels"] == 1 else ", stereo"
    return {
        "verdict": verdict,
        "reason": reason,
        "confidence": r["confidence"],
        # gauge value: peak smoothed score (the mean hides a 2 s fake inside a 10 s clip)
        "fake_probability": r["peak_probability"] or 0.0,
        "mean_probability": r["fake_probability"] or 0.0,
        "root_cause": rc,
        "timeline": timeline,
        "segments": segments,
        "tests": tests,
        "file": {"name": info["name"], "original": orig, "converted": "WAV, 16 kHz, mono",
                 "duration": r["duration"]},
        "thresholds": r["thresholds"],
        "model_version": r["model_version"],
        "opinions": r.get("opinions", {}),
        "top_band_db": r["top_band_db"],
    }


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    name = file.filename or "upload"
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, "Unsupported format. Please upload WAV, MP3, FLAC, OGG, M4A, MP4 or MOV.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")

    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        info = file_info(path, name)
        try:
            y = load_audio(path)
        except Exception as e:
            print("load_audio failed:", repr(e), flush=True)   # real reason shows in the server terminal
            hint = " M4A/MP4/MOV need ffmpeg installed; or convert the file to WAV first." if ext in (".m4a", ".mp4", ".mov") else ""
            raise HTTPException(400, f"Couldn't read this audio file ({type(e).__name__}: {str(e)[:120]}).{hint}")
        y = y[: int(MAX_DURATION_S * SR)] if len(y) > MAX_DURATION_S * SR else y
        kbps = len(data) * 8 / max(len(y) / SR, 0.1) / 1000      # file bitrate, for lossy formats
        r = analyse_routed(y, MODELS, ext, kbps)
        tests, usable = run_all(y, r, info)
        result = _build_result(y, r, tests, usable, info)
    finally:
        try:
            os.remove(path)          # privacy: uploaded audio is never kept
        except OSError:
            pass

    rid = uuid.uuid4().hex[:12]
    result["id"] = rid
    result["report_url"] = f"/report/{rid}.pdf"
    REPORTS[rid] = result
    while len(REPORTS) > 50:
        REPORTS.popitem(last=False)
    return result


@app.post("/report")
def report_from_result(result: dict = Body(...)):
    """Stateless PDF: the browser sends back the result it got from /analyze. Works on Vercel, where the
    next request can reach a different server instance than the one that did the analysis."""
    for key in ("verdict", "reason", "timeline", "segments", "tests", "file", "root_cause"):
        if key not in result:
            raise HTTPException(400, f"Result is missing '{key}'.")
    mv = result.get("model_version", "v1.0")
    pdf = build_pdf(dict(result, model=META.get(mv.split("+")[-1], META.get("v1.0", {}))))
    rid = str(result.get("id", "report"))[:20]
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="report_{rid}.pdf"'})


@app.get("/report/{rid}.pdf")
def report(rid: str):
    result = REPORTS.get(rid)
    if result is None:
        raise HTTPException(404, "Report expired. Analyse the file again.")
    mv = result.get("model_version", "v1.0")
    pdf = build_pdf(dict(result, model=META.get(mv.split("+")[-1], META.get("v1.0", {}))))
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="report_{rid}.pdf"'})


def _level_metrics(path):
    metrics = {}
    if not os.path.exists(path):
        return metrics
    with open(path) as fh:
        m = json.load(fh)
    for key in ("level1", "level2", "level2b"):
        w = m.get(key, {}).get("windows")
        if w:
            metrics[key] = {"accuracy": w["accuracy"], "auc": w["roc_auc"], "eer": w.get("eer"),
                            "clip_accuracy": m[key].get("clips", {}).get("accuracy_on_decided")}
    if "level3" in m:
        t = m["level3"]
        metrics["level3"] = {"found": t["detected"], "total": t["n_spliced"], "avg_error": t["avg_error_s"],
                             "false_alarms": t["false_alarms"], "controls": t["n_genuine_controls"]}
    if "robustness" in m:
        metrics["robustness"] = m["robustness"]
    for k, v in m.items():                       # v1.2: modern Indian TTS / Indian speech tests
        if k.startswith("level5") and isinstance(v, dict):
            metrics[k] = {x: v.get(x) for x in ("fake_caught", "fake_missed_as_genuine",
                                                 "genuine_wrongly_suspicious", "n_fake", "n_genuine")}
    return metrics


@app.get("/model-info")
def model_info():
    """Shape expected by index.html loadAbout(): metrics.levelX = {accuracy, auc, eer} or {found, total, avg_error}.
    The table shows v1.0 (the model used for full-band audio); v1.1 numbers are under metrics_v11."""
    return {
        "model": ("SVM models on 140 acoustic features. v1.0: ASVspoof 2019 LA, full-band. v1.2: adds modern Indian "
                  "TTS (Gnani) fakes, genuine Indian-English speech and MP3/phone copies (98% of unseen Gnani voices "
                  "caught, 1% false alarms on held-out Indian speech). Good-quality recordings are checked by both; "
                  "phone-call and low-bitrate audio by v1.2. Table: v1.0 on ASVspoof."),
        "metrics": _level_metrics(os.path.join(RESULTS_DIR, "metrics_v1.0.json")),
        "metrics_v11": _level_metrics(os.path.join(RESULTS_DIR, "metrics_v1.1.json")),
        "metrics_v12": _level_metrics(os.path.join(RESULTS_DIR, "metrics_v1.2.json")),
        "thresholds": {v: th for v, (_, th) in MODELS.items()},
        "limitations": [
            "Trained on English speech only (ASVspoof 2019).",
            "Edits shorter than about half a second may be missed.",
            "Background music or heavy noise can cause false alerts.",
            "Voice generators not seen in training are often missed: v1.2 caught 58% of clips from a Gnani model "
            "it never trained on, v1.0 about 72% accuracy on unseen ASVspoof attack types.",
            "Phone-call and low-bitrate audio is checked by v1.2 only, which leaves more results inconclusive.",
        ],
    }


from fastapi.staticfiles import StaticFiles  # noqa: E402

# ---------------------------------------------------------------- sample library audio
# Every labelled clip in test_samples/ is served at /samples/<folder>/<file>; frontend/library.json lists them
# (rebuild it with src/build_library.py). On Vercel this static mount goes to the CDN, outside the function bundle.
app.mount("/samples", StaticFiles(directory=os.path.join(ROOT, "test_samples")), name="samples")


# ---------------------------------------------------------------- serve the website from the same server
# Open http://localhost:8000 -> frontend/index.html. Must stay at the END of this file (after all API routes).
from fastapi.staticfiles import StaticFiles  # noqa: E402
app.mount("/", StaticFiles(directory=os.path.join(ROOT, "frontend"), html=True), name="frontend")


# ---------------------------------------------------------------- warm-up
# The first analysis is slow (numba compiles librosa's code, ~1 min on some Windows laptops).
# Do it once at start-up so the first real upload is fast. Startup waits until this finishes.
def _warm_up():
    import time
    import numpy as np
    t0 = time.time()
    print("Warming up (first run compiles the audio code, can take a minute)...", flush=True)
    rng = np.random.default_rng(0)
    t = np.arange(int(3 * SR)) / SR
    y = (0.3 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
         + 0.02 * rng.standard_normal(len(t))).astype(np.float32)
    for version, (model, th) in MODELS.items():
        r = analyse(y, model, th)
        r.setdefault("routing_reason", "")
    run_all(y, r, {"name": "warmup.wav", "ext": "WAV", "sr": SR, "channels": 1})
    print(f"Warm-up done in {time.time() - t0:.0f} s. Ready: open http://localhost:8000", flush=True)


_warm_up()
