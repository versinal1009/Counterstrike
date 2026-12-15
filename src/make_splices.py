"""
make_splices.py — builds test clips with a fake segment at a KNOWN position.

    real (same speaker) | FAKE (same speaker's cloned voice) | real (same speaker)
      ~3 s                ~2 s                                  ~3 s

ASVspoof spoof clips imitate a specific target speaker, so pairing bonafide and spoof
clips from the SAME speaker makes the splice realistic (not an obvious voice change).
Build splices ONLY from the dev set so the model has never seen these clips.

Local CLI (after downloading the dev set or a few clips):
    python src/make_splices.py --protocol ASVspoof2019.LA.cm.dev.trl.txt \
        --audio_dir ASVspoof2019_LA_dev/flac --out test_samples --n 10
"""
import argparse
import csv
import os

import numpy as np
import soundfile as sf
import librosa

try:
    from features import SR, load_audio
except ImportError:
    from src.features import SR, load_audio

FADE_S = 0.005  # 5 ms fade in/out on each piece so the joins don't click


def _trim(y):
    return librosa.effects.trim(y, top_db=30)[0]


def _fade(y, sr=SR):
    n = min(int(FADE_S * sr), len(y) // 2)
    if n > 0:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        y = y.copy()
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y


def _rms(y):
    return float(np.sqrt(np.mean(y ** 2)) + 1e-9)


def make_splice(real_a, fake, real_b, pre_s=3.0, fake_s=2.0, post_s=3.0, sr=SR):
    """Returns (audio, (fake_start_s, fake_end_s)). Inputs are 16 kHz float arrays.
    Pieces are trimmed, cut to length and loudness-matched (a real attacker would do that)."""
    a = _trim(real_a)[: int(pre_s * sr)]
    f = _trim(fake)[: int(fake_s * sr)]
    b = _trim(real_b)[: int(post_s * sr)]
    target = _rms(a)
    f = f * (target / _rms(f))
    b = b * (target / _rms(b))
    parts = [_fade(a), _fade(f), _fade(b)]
    y = np.concatenate(parts).astype(np.float32)
    y = y / max(1e-6, np.max(np.abs(y))) * 0.95
    start = len(parts[0]) / sr
    end = (len(parts[0]) + len(parts[1])) / sr
    return y, (round(start, 2), round(end, 2))


def make_genuine_control(real_a, real_b, sr=SR):
    """Two genuine clips of the same speaker joined — used to count FALSE ALARMS."""
    a, b = _fade(_trim(real_a)), _fade(_trim(real_b))
    b = b * (_rms(a) / _rms(b))
    y = np.concatenate([a, b]).astype(np.float32)
    return y / max(1e-6, np.max(np.abs(y))) * 0.95


def read_protocol(path):
    """ASVspoof protocol line: SPEAKER FILE - SYSTEM LABEL -> list of dicts."""
    rows = []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 5:
                rows.append({"speaker": p[0], "file": p[1], "system": p[3], "label": p[4]})
    return rows


def pick_speaker_sets(rows, n, seed=42, min_bona=3):
    """Speakers that have >=min_bona bonafide clips and >=1 spoof clip."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows:
        by.setdefault(r["speaker"], {"bonafide": [], "spoof": []})[r["label"]].append(r)
    good = [s for s, d in by.items() if len(d["bonafide"]) >= min_bona and d["spoof"]]
    rng.shuffle(good)
    out = []
    for spk in good[:n]:
        d = by[spk]
        bona = rng.choice(len(d["bonafide"]), size=min_bona, replace=False)
        out.append({
            "speaker": spk,
            "real": [d["bonafide"][i] for i in bona],
            "fake": d["spoof"][int(rng.integers(len(d["spoof"])))],
        })
    return out


def build_set(protocol, audio_dir, out_dir, n=10, seed=42, ext=".flac", source_name="ASVspoof 2019 LA dev"):
    """Writes spliced_XX.wav + genuine_ctrl_XX.wav into out_dir and returns label rows."""
    os.makedirs(out_dir, exist_ok=True)
    rows = read_protocol(protocol)
    sets = pick_speaker_sets(rows, n, seed)
    labels = []
    for k, s in enumerate(sets, 1):
        ld = lambda r: load_audio(os.path.join(audio_dir, r["file"] + ext))
        r1, r2, r3 = (ld(r) for r in s["real"])
        fk = ld(s["fake"])
        y, (fs, fe) = make_splice(r1, fk, r2)
        name = f"spliced_{k:02d}.wav"
        sf.write(os.path.join(out_dir, name), y, SR, subtype="PCM_16")
        labels.append({"file": name, "true_label": "partial", "fake_start": fs, "fake_end": fe,
                       "source": f"Spliced by team from {source_name} (open)",
                       "notes": f"speaker {s['speaker']}; fake {s['fake']['file']} ({s['fake']['system']})"})
        g = make_genuine_control(r2, r3)
        gname = f"genuine_ctrl_{k:02d}.wav"
        sf.write(os.path.join(out_dir, gname), g, SR, subtype="PCM_16")
        labels.append({"file": gname, "true_label": "genuine", "fake_start": "", "fake_end": "",
                       "source": f"Joined by team from {source_name} (open)",
                       "notes": f"speaker {s['speaker']}; two genuine clips joined (false-alarm check)"})
    return labels


def write_labels(labels, path):
    cols = ["file", "true_label", "fake_start", "fake_end", "source", "notes"]
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerows(labels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--out", default="test_samples")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    lab = build_set(a.protocol, a.audio_dir, a.out, a.n, a.seed)
    write_labels(lab, os.path.join(a.out, "labels.csv"))
    print(f"wrote {len(lab)} clips to {a.out}/ and appended to labels.csv")
