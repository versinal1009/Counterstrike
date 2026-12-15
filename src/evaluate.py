"""
evaluate.py — metrics for Level 1, 2 and 3 + threshold tuning.

The Kaggle notebook imports these functions. You can also run it locally on the
labelled demo clips (test_samples/labels.csv) once you have model.pkl:

    python src/evaluate.py --models models --samples test_samples

It adds a "test_samples" section to results/metrics.json and rewrites results/metrics.md.
"""
import argparse
import csv
import json
import os

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)


# ---------------------------------------------------------------- classification metrics
def compute_eer(y_true, scores):
    """Equal Error Rate: where false-accept rate == false-reject rate. Lower is better."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def binary_metrics(y_true, scores, threshold=0.5):
    """y_true: 1 = fake, 0 = genuine. scores: fake probability."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores >= threshold).astype(int)
    out = {
        "n": int(len(y_true)), "n_fake": int(y_true.sum()), "n_genuine": int((1 - y_true).sum()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if len(set(y_true.tolist())) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
        out["eer"], out["eer_threshold"] = compute_eer(y_true, scores)
    return out


def verdict_metrics(true_labels, verdicts):
    """Clip-level, the way the APP judges: GENUINE vs SUSPICIOUS, INCONCLUSIVE counted apart.
    true_labels: 'genuine' / 'fake' / 'partial'."""
    t = np.array([0 if l == "genuine" else 1 for l in true_labels])
    v = np.array(verdicts)
    decided = v != "INCONCLUSIVE"
    pred = (v == "SUSPICIOUS").astype(int)
    out = {"n_clips": int(len(v)),
           "inconclusive_rate": float(np.mean(~decided)) if len(v) else 0.0,
           "counts": {k: int(np.sum(v == k)) for k in ("GENUINE", "SUSPICIOUS", "INCONCLUSIVE")}}
    if decided.any():
        out["accuracy_on_decided"] = float(np.mean(pred[decided] == t[decided]))
        out["confusion_matrix_decided"] = confusion_matrix(t[decided], pred[decided], labels=[0, 1]).tolist()
    return out


# ---------------------------------------------------------------- threshold tuning
def tune_thresholds(y_true, scores, target_fpr=0.02):
    """Pick thresholds from VALIDATION window scores (not guessed):
       flag   = score that only `target_fpr` of genuine windows exceed
       review = EER threshold (the 'coin-flip' point), kept below flag
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    gen = scores[y_true == 0]
    flag = float(np.clip(np.quantile(gen, 1 - target_fpr), 0.5, 0.95))
    _, eer_thr = compute_eer(y_true, scores)
    review = float(np.clip(min(eer_thr, flag - 0.05), 0.3, 0.9))
    return {"flag": round(flag, 3), "review": round(review, 3)}


# ---------------------------------------------------------------- timeline (Level 3)
def timestamp_error(true_seg, found_seg):
    return (abs(true_seg[0] - found_seg[0]) + abs(true_seg[1] - found_seg[1])) / 2


def _overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def timeline_metrics(items):
    """items: list of dicts {true_label, true_seg (start,end) or None, segments [(s,e,peak)...]}
    - detection: a partial clip counts as found if any detected segment overlaps the true one
    - error: start/end error of the best-overlapping segment
    - false alarms: genuine clips with ANY detected segment"""
    partial = [it for it in items if it["true_label"] == "partial"]
    genuine = [it for it in items if it["true_label"] == "genuine"]
    found, errs, s_errs, e_errs, per_clip = 0, [], [], [], []
    for it in partial:
        ts = it["true_seg"]
        best = max(it["segments"], key=lambda s: _overlap(ts, s), default=None)
        hit = best is not None and _overlap(ts, best) > 0
        if hit:
            found += 1
            errs.append(timestamp_error(ts, best))
            s_errs.append(abs(ts[0] - best[0]))
            e_errs.append(abs(ts[1] - best[1]))
        per_clip.append({"file": it.get("file"), "true": list(ts),
                         "found": list(best[:2]) if hit else None})
    fa = sum(1 for it in genuine if it["segments"])
    return {
        "n_spliced": len(partial), "detected": found,
        "detection_rate": found / len(partial) if partial else None,
        "avg_error_s": float(np.mean(errs)) if errs else None,
        "avg_start_error_s": float(np.mean(s_errs)) if s_errs else None,
        "avg_end_error_s": float(np.mean(e_errs)) if e_errs else None,
        "n_genuine_controls": len(genuine), "false_alarms": fa,
        "per_clip": per_clip,
    }


# ---------------------------------------------------------------- outputs
def save_confusion_png(cm, path, title="Confusion matrix"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4, 3.6), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Genuine", "Fake"])
    ax.set_yticks([0, 1], ["Genuine", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def write_metrics_md(m, path):
    L = ["# Evaluation results", ""]
    meta = m.get("meta", {})
    if meta:
        L += [f"- Dataset: {meta.get('dataset', '')}",
              f"- Model: {meta.get('model', '')}",
              f"- scikit-learn {meta.get('sklearn_version', '')}, librosa {meta.get('librosa_version', '')}",
              f"- Thresholds: {meta.get('thresholds', {})}", ""]
    L += ["| Test | Window accuracy | AUC | EER | Clip verdict accuracy | Inconclusive |",
          "|---|---|---|---|---|---|"]
    names = {"level1": "Level 1 — held-out split (same speakers)",
             "level2": "Level 2 — dev set (unseen speakers)",
             "level2b": "Level 2b — eval set (unseen speakers + unseen attacks)",
             "test_samples": "Demo test samples"}
    for k, name in names.items():
        if k not in m:
            continue
        w, c = m[k].get("windows", {}), m[k].get("clips", {})
        L.append(f"| {name} | {_pct(w.get('accuracy'))} | {_num(w.get('roc_auc'))} | "
                 f"{_pct(w.get('eer'))} | {_pct(c.get('accuracy_on_decided'))} | "
                 f"{_pct(c.get('inconclusive_rate'))} |")
    if "level3" in m:
        t = m["level3"]
        L += ["", "## Level 3 — timeline on spliced clips", "",
              f"- Fake segment found in **{t['detected']} / {t['n_spliced']}** clips",
              f"- Average start/end error: **{_num(t['avg_error_s'], 2)} s**",
              f"- False alarms on genuine clips: **{t['false_alarms']} / {t['n_genuine_controls']}**"]
    L += ["", "Window metrics use 1 s windows; clip verdicts use the app's GENUINE / SUSPICIOUS / "
          "INCONCLUSIVE logic (accuracy counted only on clips that got a decision)."]
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


# ---------------------------------------------------------------- local CLI
def evaluate_samples(models_dir, samples_dir, labels_csv):
    try:
        from timeline import load_model, analyse_file
    except ImportError:
        from src.timeline import load_model, analyse_file
    model, th = load_model(models_dir)
    rows = list(csv.DictReader(open(labels_csv)))
    items, true, verd, wy, ws = [], [], [], [], []
    for r in rows:
        p = os.path.join(samples_dir, r["file"])
        if not os.path.exists(p):
            print("missing:", p)
            continue
        res = analyse_file(p, model, th)
        lab = r["true_label"].strip().lower()
        print(f"{r['file']:28s} true={lab:8s} -> {res['verdict']:12s} "
              f"segments={[(s[0], s[1]) for s in res['segments']]}")
        true.append(lab)
        verd.append(res["verdict"])
        seg = None
        if lab == "partial" and r.get("fake_start"):
            seg = (float(r["fake_start"]), float(r["fake_end"]))
        items.append({"file": r["file"], "true_label": lab, "true_seg": seg, "segments": res["segments"]})
        # window-level labels only where we know them exactly
        for t0, sc in zip(res["times"], res["raw"]):
            if sc is None:
                continue
            if lab == "genuine":
                wy.append(0); ws.append(sc)
            elif lab == "fake":
                wy.append(1); ws.append(sc)
    out = {"clips": verdict_metrics(true, verd)}
    if wy and len(set(wy)) == 2:
        out["windows"] = binary_metrics(wy, ws, th["flag"])
    if any(i["true_label"] == "partial" for i in items):
        out["timeline"] = timeline_metrics(items)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--samples", default="test_samples")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    mpath = os.path.join(a.results, "metrics.json")
    metrics = json.load(open(mpath)) if os.path.exists(mpath) else {}
    metrics["test_samples"] = evaluate_samples(a.models, a.samples,
                                               a.labels or os.path.join(a.samples, "labels.csv"))
    json.dump(metrics, open(mpath, "w"), indent=2)
    write_metrics_md(metrics, os.path.join(a.results, "metrics.md"))
    print(json.dumps(metrics["test_samples"]["clips"], indent=2))
