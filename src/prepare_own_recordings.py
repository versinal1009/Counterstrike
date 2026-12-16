"""
prepare_own_recordings.py — turn your own recordings (MP4 / M4A / MP3 / WAV, phone or laptop) into labelled
GENUINE clips for training and testing. Needs ffmpeg (installed).

    py -3.11 src/prepare_own_recordings.py --in "C:\\Users\\tanma\\Videos\\my_voice" --speaker tanmay
    py -3.11 src/prepare_own_recordings.py --in "D:\\friend_recordings" --speaker rohan

What it does:
  * reads every audio/video file in the folder (MP4 video is fine: only the sound is used)
  * converts to mono WAV at 24 kHz (same rate the Gnani fakes are saved at, so sample rate gives nothing away)
  * cuts long recordings into ~8 s pieces and drops pieces that are mostly silence
  * appends rows to test_samples/own_voice/labels.csv  (true_label=genuine, source=team recording, consent)

Only use recordings of people who agreed to it (your own voice, teammates who said yes).
"""
import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import features  # noqa: E402,F401  (registers the soxr stand-in on Windows before librosa loads)
import librosa  # noqa: E402
import soundfile as sf  # noqa: E402

EXTS = {".mp4", ".m4a", ".mp3", ".wav", ".flac", ".ogg", ".aac", ".mov", ".webm", ".3gp", ".opus"}
SR_OUT = 24000
PIECE_S = 8.0
MIN_PIECE_S = 3.0


def speech_fraction(y, sr):
    rms = librosa.feature.rms(y=y, frame_length=int(0.032 * sr), hop_length=int(0.01 * sr))[0]
    db = 20 * np.log10(rms + 1e-10)
    return float(np.mean(db > db.max() - 35))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="folder with your recordings")
    ap.add_argument("--speaker", required=True, help="short name, e.g. tanmay (no spaces)")
    ap.add_argument("--out", default=os.path.join(ROOT, "test_samples", "own_voice"))
    ap.add_argument("--device", default="phone", help="what recorded it: phone / laptop / ...")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    labels = os.path.join(a.out, "labels.csv")
    fields = ["file", "true_label", "fake_start", "fake_end", "source", "notes"]
    if not os.path.exists(labels):
        with open(labels, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=fields).writeheader()

    files = sorted(f for f in os.listdir(a.inp) if os.path.splitext(f)[1].lower() in EXTS)
    if not files:
        sys.exit(f"No audio/video files found in {a.inp}")
    made = 0
    for f in files:
        path = os.path.join(a.inp, f)
        try:
            y, _ = librosa.load(path, sr=SR_OUT, mono=True, res_type="polyphase")
        except Exception as e:
            print(f"skip {f}: couldn't read ({e})")
            continue
        n = int(PIECE_S * SR_OUT)
        pieces = [y[i:i + n] for i in range(0, len(y), n)]
        base = os.path.splitext(f)[0].replace(" ", "_")[:30]
        for k, p in enumerate(pieces):
            if len(p) < MIN_PIECE_S * SR_OUT or speech_fraction(p, SR_OUT) < 0.4:
                continue
            p = p / max(1e-6, float(np.max(np.abs(p)))) * 0.9
            name = f"own_{a.speaker}_{base}_{k:02d}.wav"
            sf.write(os.path.join(a.out, name), p.astype(np.float32), SR_OUT, subtype="PCM_16")
            with open(labels, "a", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=fields).writerow({
                    "file": name, "true_label": "genuine", "fake_start": "", "fake_end": "",
                    "source": f"Team recording, speaker {a.speaker} (consent given)",
                    "notes": f"{a.device}; from {f} piece {k}; {len(p) / SR_OUT:.1f} s"})
            made += 1
        print(f"{f}: {len(y) / SR_OUT:.0f} s -> pieces kept so far {made}")
    print(f"\nDone: {made} genuine clips in {a.out}")


if __name__ == "__main__":
    main()
