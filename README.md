# AWAAZ — explainable deepfake voice detector
CyberStrike 2026 · ROOT PROBE · PS 02 — AI-Based Deepfake and Voice Impersonation Detection

Upload a recording → verdict (GENUINE / SUSPICIOUS / INCONCLUSIVE), the **seconds** that look synthetic, **9 tests** explaining why, likely root cause, spectrogram and a PDF case report.

## Run it
```bash
pip install -r requirements.txt          # + ffmpeg on PATH
py -3.11 -m uvicorn api:app --port 8000   # then open http://localhost:8000
```
Quick check without the UI: `python src/timeline.py test_samples/splices/spliced_03.wav models`

## Hosting
- **Cloudflare Containers** (recommended): see [CLOUDFLARE.md](CLOUDFLARE.md) — GitHub Actions deploys on every push to `main`.
- **Vercel**: `pyproject.toml` + `vercel.json` (no ffmpeg there, so no MP4/M4A).
- **Laptop + Cloudflare Tunnel**: `cloudflared tunnel --url http://localhost:8000 --protocol http2`.

## Pipeline
upload → validate + convert to 16 kHz mono (`features.load_audio`) → 1 s windows every 0.5 s → 140 features → SVM probability per window → median smoothing → segments → verdict (`timeline.py`) → acoustic tests 1–8 + root cause (`tests.py`) → JSON to the UI / PDF (`report.py`). The uploaded audio is deleted straight after analysis.

| File | What it does |
|---|---|
| `src/features.py` | SHARED with Kaggle training: loading, windows, 140 features |
| `src/timeline.py` | scoring, smoothing, segments, verdict |
| `src/tests.py` | acoustic tests 1–8, ML test 9, root cause |
| `src/report.py` | PDF case report |
| `src/evaluate.py` | Level 1–3 metrics → `results/metrics.json` |
| `src/make_splices.py` | spliced test clips with known fake positions |
| `src/robustness.py` | false alarms on genuine audio after MP3 / resampling / phone band |
| `src/router.py` | picks model v1.0 / v1.2 (or both) for each recording |
| `src/check_samples.py` | scores any folder of labelled clips with the full app pipeline |
| `src/build_library.py` | lists all labelled clips in `frontend/library.json` for the sample library |
| `src/make_tts_fakes.py` | generates labelled Gnani TTS fakes and checks them with the app |
| `src/prepare_own_recordings.py` | turns your own recordings (MP4 etc.) into labelled genuine clips |
| `api.py` | FastAPI: `/analyze`, `/model-info`, `/report/{id}.pdf` |
| `frontend/index.html` | the UI (`?demo=1` shows a sample result without the backend) |

## Models, picked per file (`src/router.py`)
| Model | Trained on | Used for |
|---|---|---|
| **v1.0** (`models/v1_0`) | ASVspoof 2019 LA, full-band 16 kHz | good-quality recordings (together with v1.2) |
| **v1.1** (`models/v1_1`) | v1.0 data + an MP3 / phone / resampled copy of every clip, 7 kHz cut-off | fallback only |
| **v1.2** (`models/v1_2`) | v1.1 recipe + 175 Gnani TTS fakes (76 voices, 2 models) + 567 genuine Indian-English clips (team recordings, Common Voice) | good-quality recordings (with v1.0); phone / low-bitrate audio alone |

Good-quality recordings get both opinions. SUSPICIOUS needs v1.2: v1.2 flags it and v1.0 agrees or is unsure, or v1.2 flags most of the clip (a fully AI-made voice). v1.0 alone never decides SUSPICIOUS, because it was trained only on British studio speech and flags genuine Indian phone voices. When the models disagree the answer is INCONCLUSIVE.

## Sample library (website)
"No file handy? Try one from our sample library" on the upload screen lists **267 labelled clips in 4 sets**: the team test set (25 ASVspoof dev clips), spliced clips (20), modern Indian AI voices (220 Gnani clips, marked whether the voice was used in training) and our own voices. Each shows the correct answer; after "Check it" the result says whether the app got it right. Clips are served from `/samples/…` and listed in `frontend/library.json` — rebuild it with `py -3.11 src/build_library.py` after adding clips. The File check and ML classifier lines on the result screen say which model(s) decided and why.

## Results
**ASVspoof 2019 LA (AUC):**
| Test | v1.0 | v1.1 | v1.2 |
|---|---|---|---|
| Level 1 — held-out train split, same speakers | 0.999 | 0.951 | 0.947 |
| Level 2 — dev set, unseen speakers | 0.996 | 0.886 | 0.881 |
| Level 2b — eval set, unseen attack types | 0.789 | 0.762 | 0.773 |
| Level 3 — spliced clips: found / avg error / false alarms | 10/10, 0.18 s, 0/10 | 9/10, 0.32 s, 0/10 | 9/10, 0.40 s, 3/10 |

**Modern Indian TTS and real Indian speech (v1.2, never seen in training):**
| Test | Result |
|---|---|
| Gnani voices held out of training (15 voices, 45 clips) | **98% caught**, 0% called genuine |
| Same, after MP3 64 kbps | 98% caught |
| Gnani model never trained on (timbre-v3.0, leave-one-model-out) | 58% caught, 3% called genuine, rest inconclusive |
| Held-out genuine Indian-English speech (140 Common Voice clips) | 1% wrongly flagged |
| Same, after MP3 64 kbps | 1% wrongly flagged |
| For comparison: v1.0 on 11 Gnani clips | 2/11 caught |

**Real-world formats (whole app, 10 genuine + 10 spliced ASVspoof dev clips each, `src/robustness.py`):**
| Format | Model(s) | Genuine wrongly SUSPICIOUS | Genuine INCONCLUSIVE | Splices caught |
|---|---|---|---|---|
| original 16 kHz WAV / 44.1 kHz WAV / MP3 128k | v1.0 + v1.2 | 0–1/10 | 2–3/10 | 10/10 |
| MP3 64 kbps | v1.2 | 1–2/10 | 6–7/10 | 9/10 |
| MP3 32 kbps | v1.2 | 2/10 | 6/10 | 6/10 |
| phone band 8 kHz | v1.2 | 3/10 | 5/10 | 7/10 |
| AAC / M4A 96 kbps | v1.2 | 2/10 | 6/10 | 9/10 |

**Whole app on labelled sets (`src/check_samples.py`, final routing):**
| Set | SUSPICIOUS | INCONCLUSIVE | GENUINE | Accuracy on decided |
|---|---|---|---|---|
| Team test set: 10 genuine | 1 | 4 | 5 | |
| Team test set: 5 fully fake | 4 | 1 | 0 | |
| Team test set: 10 spliced (timing error 0.28 s) | 10 | 0 | 0 | 19/20 = 95% |
| Spliced clips: 10 genuine controls | 0 | 3 | 7 | |
| Spliced clips: 10 spliced (timing error 0.18 s) | 9 | 1 | 0 | 16/16 = 100% |
| Gnani voices NOT used in training (45) | 36 (80%) | 8 | 1 | |
| Gnani voices used in training (175) | 167 | 8 | 0 | |
| Own voice, WhatsApp (2 pieces of 1 recording) | 1 | 1 | 0 | — known weak spot |

**Known weak spot:** genuine Indian voices recorded on phones / WhatsApp. One of our two own-voice clips is flagged by both models. More team recordings in training (v1.3) is the fix; until then treat a SUSPICIOUS on a phone recording as "check further".

Small samples (10 per row): treat as indicative. Gnani test clips share sentences with the training clips (different voices), so the 98% is likely optimistic; the leave-one-model-out 58% is the realistic "new generator" figure.

## Data and ethics
Open datasets only (ASVspoof 2019 LA). Every test clip's source is listed in `test_samples/**/labels.csv`. Results are probabilities, not proof; timestamps are ±0.5 s.
