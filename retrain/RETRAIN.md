> **Done (15 Dec, 21:35).** v1.1 trained with `retrain_v11_cell.py`; it lives in `models/v1_1/` (its own `features.py` is kept there for the record). The app now routes each file to v1.0 or v1.1, see `src/router.py`. Results: `results/metrics_v1.1.md`, `results/robustness_routed.json`.

# Retrain v1.1: make the model survive MP3s, phones and resampling

## Why

`src/robustness.py` on the v1.0 model, with 9 genuine ASVspoof dev clips:

| Same genuine clip, saved as… | Wrongly SUSPICIOUS |
|---|---|
| original 16 kHz WAV | 0 / 9 |
| WAV resampled to 44.1 kHz | **9 / 9** |
| MP3 128 kbps | **9 / 9** |
| MP3 64 kbps | **9 / 9** |
| phone band (8 kHz) | **9 / 9** |
| AAC / M4A 96 kbps (kept at 16 kHz) | 0 / 9 |

The model learned a shortcut: energy at 7.5–8 kHz means "genuine". Resampling or compression removes that band, so **every real-world recording looks fake**. That includes your team's phone recordings.

## Fix (two parts, both in the Kaggle notebook)

1. **Band-limit at 7 kHz in features.py.** Use `retrain/features.py`. It is the same file plus a 7 kHz low-pass inside `load_audio()` / `prepare()`. This removes the shortcut for training and for the app.
2. **Augment the training set.** Add a degraded copy of each training clip with the same label, so the model also sees phone-like and compressed audio.

### Cell A: replace features.py
Paste `retrain/features.py` into the first cell instead of the old one.

### Cell B: augmentation (paste after features.py)

```python
import numpy as np, librosa, subprocess, tempfile, os, random

def degrade(y, sr=16000, kind=None):
    """Return a degraded copy of a 16 kHz signal. Same label as the original."""
    kind = kind or random.choice(["resample", "phone", "mp3"])
    if kind == "resample":                        # 16k -> 44.1k -> 16k (like a phone/laptop recording)
        return librosa.resample(librosa.resample(y, orig_sr=sr, target_sr=44100), orig_sr=44100, target_sr=sr)
    if kind == "phone":                           # 8 kHz phone line
        return librosa.resample(librosa.resample(y, orig_sr=sr, target_sr=8000), orig_sr=8000, target_sr=sr)
    # mp3 round trip through ffmpeg (Kaggle has ffmpeg; if not: !apt-get -y install ffmpeg)
    import soundfile as sf
    d = tempfile.mkdtemp(); w, m = os.path.join(d, "a.wav"), os.path.join(d, "a.mp3")
    sf.write(w, y, sr)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", w, "-b:a", random.choice(["64k", "128k"]), m], check=True)
    out, _ = librosa.load(m, sr=sr, mono=True)
    return out

def clip_rows_augmented(path):
    """Original + one degraded copy, both through the SAME prepare() + windows_features()."""
    y_raw, _ = librosa.load(path, sr=SR, mono=True)
    rows = []
    for y in (y_raw, degrade(y_raw)):
        starts, X, silent = windows_features(prepare(y))
        rows.append(X[~silent])
    return np.vstack(rows)
```

In the feature-extraction loop, call `clip_rows_augmented(path)` **for training clips only**, instead of `clip_training_rows(path)`. Don't augment the held-out or dev/eval sets (keep them comparable with v1.0). Feature extraction takes about twice as long. If you're short on time, use 1,500 + 1,500 clips.

### Cell C: retrain, then evaluate exactly as before
Same `make_pipeline(StandardScaler(), SVC(probability=True, C=10))`, same `GroupShuffleSplit`, same `evaluate.py` levels. Save `model.pkl`, `thresholds.json` and `model_meta.json` (now showing `VERSION: 1.1`).

## After downloading the new model
1. Copy `retrain/features.py` → `src/features.py` (**the golden rule**: app and training must match).
2. Put the new `model.pkl` / `thresholds.json` / `model_meta.json` in `models/`.
3. `python src/robustness.py --models models test_samples/splices/genuine_ctrl_*.wav` should show a low false-alarm rate on every row.
4. `python src/evaluate.py ...` again. Expect Level 1/2 to drop a little. That is the honest price of robustness; put both versions on the slide.
5. Only then start the API with `TRUST_ALL_INPUTS=1` to switch off the safety guard.

**If there's no time to retrain:** keep the guard on (the default). Compressed or resampled uploads that the model calls fake are shown as INCONCLUSIVE with an explanation, so nobody gets falsely accused. Demo with 16 kHz WAV/FLAC files, and present the robustness table as a known limitation and your next step.
