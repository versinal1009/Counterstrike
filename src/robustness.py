"""
robustness.py — does the model survive real-world formats? (Level 5 — add to the About tab / slide.)

Takes GENUINE clips, re-encodes each one the way real recordings arrive, and counts how often
the app wrongly says SUSPICIOUS. Needs ffmpeg on PATH.

    python src/robustness.py --models models test_samples/splices/genuine_ctrl_*.wav

v1.0 result (15 Dec, 19:xx): resample to 44.1 kHz, MP3 128k/64k and 8 kHz phone band
-> genuine clips flagged SUSPICIOUS ~100% of the time. Retrain with retrain/ and re-run this.
Writes results/robustness.json.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import load_audio  # noqa: E402
from router import load_models, analyse_routed  # noqa: E402

CONDITIONS = {
    "original (16 kHz WAV)": [],
    "resampled to 44.1 kHz WAV": ["-ar", "44100"],
    "MP3 128 kbps, 44.1 kHz": ["-ar", "44100", "-b:a", "128k"],
    "MP3 64 kbps": ["-b:a", "64k"],
    "MP3 64 kbps, 44.1 kHz": ["-ar", "44100", "-b:a", "64k"],
    "MP3 32 kbps, 44.1 kHz": ["-ar", "44100", "-b:a", "32k"],
    "phone band (8 kHz)": ["-ar", "8000"],
    "AAC / M4A 96 kbps": ["-c:a", "aac", "-b:a", "96k"],
}
EXT = {"MP3 128 kbps, 44.1 kHz": ".mp3", "MP3 64 kbps": ".mp3", "MP3 64 kbps, 44.1 kHz": ".mp3",
       "MP3 32 kbps, 44.1 kHz": ".mp3", "AAC / M4A 96 kbps": ".m4a"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results/robustness_routed.json")
    ap.add_argument("clips", nargs="+", help="GENUINE clips only")
    a = ap.parse_args()
    models = load_models(a.models)
    tmp = tempfile.mkdtemp()
    out = {}
    for name, args in CONDITIONS.items():
        counts = {"GENUINE": 0, "SUSPICIOUS": 0, "INCONCLUSIVE": 0}
        used = {}
        for clip in a.clips:
            dst = os.path.join(tmp, "x" + EXT.get(name, ".wav"))
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", clip, *args, dst], check=True)
            yy = load_audio(dst)
            kbps = os.path.getsize(dst) * 8 / max(len(yy) / 16000, 0.1) / 1000
            r = analyse_routed(yy, models, os.path.splitext(dst)[1], kbps)
            counts[r["verdict"]] += 1
            used[r["model_version"]] = used.get(r["model_version"], 0) + 1
        n = len(a.clips)
        out[name] = {**counts, "n": n, "false_alarm_rate": counts["SUSPICIOUS"] / n, "models_used": used}
        print(f"{name:28s} wrongly SUSPICIOUS {counts['SUSPICIOUS']:>2}/{n}   "
              f"(GENUINE {counts['GENUINE']}, INCONCLUSIVE {counts['INCONCLUSIVE']})  models {used}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
