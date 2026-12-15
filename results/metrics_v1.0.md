# Evaluation results

- Dataset: ASVspoof 2019 LA — 2500+2500 training clips, 1 s windows (0.5 s hop)
- Model: StandardScaler + SVC(C=10, rbf, probability=True) on 140 features
- scikit-learn 1.6.1, librosa 0.11.0
- Thresholds: {'flag': 0.5, 'review': 0.45, 'full_fraction': 0.7, 'min_windows': 2, 'smooth_k': 3}

| Test | Window accuracy | AUC | EER | Clip verdict accuracy | Inconclusive |
|---|---|---|---|---|---|
| Level 1 — held-out split (same speakers) | 98.9% | 0.999 | 1.1% | 99.6% | 8.9% |
| Level 2 — dev set (unseen speakers) | 97.1% | 0.996 | 2.7% | 97.8% | 11.6% |
| Level 2b — eval set (unseen speakers + unseen attacks) | 71.9% | 0.789 | 28.7% | 80.9% | 17.2% |

## Level 3 — timeline on spliced clips

- Fake segment found in **10 / 10** clips
- Average start/end error: **0.18 s**
- False alarms on genuine clips: **0 / 10**

Window metrics use 1 s windows; clip verdicts use the app's GENUINE / SUSPICIOUS / INCONCLUSIVE logic (accuracy counted only on clips that got a decision).
