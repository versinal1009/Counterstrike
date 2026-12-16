# Evaluation results

- Dataset: ASVspoof 2019 LA (2000+2000 clips) + 175 Gnani TTS fakes + 567 genuine Indian-English clips (team recordings, Common Voice), each with one MP3/phone/resampled copy; 1 s windows (0.5 s hop)
- Model: StandardScaler + SVC(C=10, rbf, probability=True, class_weight=balanced) on 140 features, 7 kHz band-limit
- scikit-learn 1.6.1, librosa 0.11.0
- Thresholds: {'flag': 0.829, 'review': 0.401, 'full_fraction': 0.7, 'min_windows': 2, 'smooth_k': 3}

| Test | Window accuracy | AUC | EER | Clip verdict accuracy | Inconclusive |
|---|---|---|---|---|---|
| Level 1 — held-out split (same speakers) | 87.3% | 0.947 | 12.2% | 97.2% | 22.5% |
| Level 2 — dev set (unseen speakers) | 79.8% | 0.881 | 19.8% | 78.3% | 33.6% |
| Level 2b — eval set (unseen speakers + unseen attacks) | 67.5% | 0.773 | 30.4% | 83.4% | 43.9% |

## Level 3 — timeline on spliced clips

- Fake segment found in **9 / 10** clips
- Average start/end error: **0.40 s**
- False alarms on genuine clips: **3 / 10**

Window metrics use 1 s windows; clip verdicts use the app's GENUINE / SUSPICIOUS / INCONCLUSIVE logic (accuracy counted only on clips that got a decision).

## Modern Indian TTS and real Indian speech (never seen in training)

| Test | Fakes caught | Fakes called GENUINE | Genuine wrongly SUSPICIOUS | n fake / n genuine |
|---|---|---|---|---|
| unseen_gnani_voices | 98% | 0% | n/a | 45 / 0 |
| indian_genuine | n/a | n/a | 1% | 0 / 140 |
| genuine_cv_indian | n/a | n/a | 1% | 0 / 140 |
| genuine_after_mp3_64k | n/a | n/a | 1% | 0 / 140 |
| unseen_gnani_mp3_64k | 98% | 0% | n/a | 45 / 0 |
| lomo_timbre_v3 | 58% | 3% | n/a | 102 / 0 |
| lomo_genuine | n/a | n/a | 1% | 0 / 140 |

Held-out Gnani voices: Ambuja, Hemraj, Kaveri, Kirra, Lakshmi, Mahendra, Priyasharm, Rajni, Rekha, Reshma, Saanvi, Sunaina, Tarika, Vikrant, Vinod
