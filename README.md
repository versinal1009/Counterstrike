# AWAAZ — explainable deepfake voice detector
CyberStrike 2026 · ROOT PROBE · PS 02 — AI-Based Deepfake and Voice Impersonation Detection

Upload a recording → verdict (GENUINE / SUSPICIOUS / INCONCLUSIVE), the **seconds** that look synthetic, **9 tests** explaining why, likely root cause, spectrogram and a PDF case report.

## Run it
```bash
pip install -r requirements.txt          # + ffmpeg on PATH
py -3.11 -m uvicorn api:app --port 8000   # then open http://localhost:8000
```
Quick check without the UI: `python src/timeline.py test_samples/splices/spliced_03.wav models`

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
| `src/router.py` | picks model v1.0 or v1.1 for each recording |
| `api.py` | FastAPI: `/analyze`, `/model-info`, `/report/{id}.pdf` |
| `frontend/index.html` | the UI (`?demo=1` shows a sample result without the backend) |

## Two models, picked per file (`src/router.py`)
| Model | Trained on | Used for |
|---|---|---|
| **v1.0** (`models/v1_0`) | ASVspoof 2019 LA, full-band 16 kHz | good-quality, full-band recordings |
| **v1.1** (`models/v1_1`) | same + an MP3 / phone / resampled copy of every clip, 7 kHz cut-off | phone calls, band-limited audio, lossy files under 96 kbps |

The File check test shows which model was used and why.

## Results
| Test | v1.0 AUC | v1.1 AUC |
|---|---|---|
| Level 1 — held-out, same speakers | 0.999 | 0.951 |
| Level 2 — dev set, unseen speakers | 0.996 | 0.886 |
| Level 2b — eval set, unseen attack types | 0.789 | 0.762 |
| Level 3 — spliced clips: found / avg error / false alarms | 10/10, 0.18 s, 0/10 | 9/10, 0.32 s, 0/10 |

**Real-world formats (routed app, 10 genuine + 10 spliced dev clips each, `src/robustness.py`):**
| Format | Model | Genuine wrongly SUSPICIOUS | Splices caught |
|---|---|---|---|
| original 16 kHz WAV | v1.0 | 0/10 | 10/10 |
| 44.1 kHz WAV | v1.0 | 1/10 | 10/10 |
| MP3 128 kbps | v1.0 | 1/10 | 10/10 |
| MP3 64 kbps | v1.1 | 0/10 | 9/10 |
| MP3 32 kbps (44.1 kHz) | v1.1 | 0/10 | 8/10 |
| phone band 8 kHz | v1.1 | 2/10 | 10/10 |
| AAC / M4A 96 kbps | v1.1 | 0/10 | 9/10 |

Before routing, v1.0 alone flagged 9–10 of 10 genuine MP3 / phone clips. Small samples: treat as indicative.

## Data and ethics
Open datasets only (ASVspoof 2019 LA). Every test clip's source is listed in `test_samples/**/labels.csv`. Results are probabilities, not proof; timestamps are ±0.5 s.
