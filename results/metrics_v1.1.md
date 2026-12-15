# Evaluation results

- Dataset: ASVspoof 2019 LA — 2500+2500 training clips + one degraded copy each (MP3 / resample / phone), 1 s windows (0.5 s hop)
- Model: StandardScaler + SVC(C=10, rbf, probability=True) on 140 features, 7 kHz band-limit
- scikit-learn 1.6.1, librosa 0.11.0
- Thresholds: {'flag': 0.874, 'review': 0.452, 'full_fraction': 0.7, 'min_windows': 2, 'smooth_k': 3}

| Test | Window accuracy | AUC | EER | Clip verdict accuracy | Inconclusive |
|---|---|---|---|---|---|
| Level 1 — held-out split (same speakers) | 88.1% | 0.951 | 11.4% | 97.5% | 19.5% |
| Level 2 — dev set (unseen speakers) | 80.9% | 0.886 | 19.4% | 86.7% | 33.3% |
| Level 2b — eval set (unseen speakers + unseen attacks) | 64.1% | 0.762 | 31.6% | 84.9% | 43.6% |

## Level 3 — timeline on spliced clips

- Fake segment found in **9 / 10** clips
- Average start/end error: **0.32 s**
- False alarms on genuine clips: **0 / 10**

Window metrics use 1 s windows; clip verdicts use the app's GENUINE / SUSPICIOUS / INCONCLUSIVE logic (accuracy counted only on clips that got a decision).

## Robustness — same dev clips after real-world processing

| Condition | Genuine wrongly SUSPICIOUS | Fakes caught |
|---|---|---|
| original | 13% | 71% |
| resampled_44k | 14% | 71% |
| mp3_128k | 15% | 71% |
| mp3_64k | 13% | 71% |
| phone_8k | 12% | 71% |
