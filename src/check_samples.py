"""
check_samples.py — run every clip in a folder (with labels.csv) through the app's exact pipeline and score it.

    py -3.11 src/check_samples.py test_samples/asvspoof_set
    py -3.11 src/check_samples.py test_samples/tts_gnani
    py -3.11 src/check_samples.py test_samples/own_voice

labels.csv columns: file, true_label (genuine / fake / partial), fake_start, fake_end, source, notes
Writes results/check_<folder>.csv and prints a summary you can put on a slide.
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import load_audio  # noqa: E402
from router import load_models, analyse_routed  # noqa: E402


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: py -3.11 src/check_samples.py <folder with labels.csv>")
    folder = sys.argv[1]
    models = load_models(os.path.join(ROOT, "models"))
    rows = list(csv.DictReader(open(os.path.join(folder, "labels.csv"), encoding="utf-8")))
    out = []
    print(f"{'file':28s} {'truth':8s} {'verdict':13s} {'model':10s} {'segments':22s} note")
    for r in rows:
        p = os.path.join(folder, r["file"])
        if not os.path.exists(p):
            continue
        y = load_audio(p)
        kbps = os.path.getsize(p) * 8 / max(len(y) / 16000, 0.1) / 1000
        res = analyse_routed(y, models, os.path.splitext(p)[1].lower(), kbps)
        truth = r["true_label"].strip().lower()
        v = res["verdict"]
        segs = [(round(s[0], 2), round(s[1], 2)) for s in res["segments"]]
        note, err = "", None
        if truth == "genuine":
            ok = v != "SUSPICIOUS"
            note = "ok" if v == "GENUINE" else ("unsure" if v == "INCONCLUSIVE" else "FALSE ALARM")
        else:
            ok = v == "SUSPICIOUS"
            note = "caught" if ok else ("unsure" if v == "INCONCLUSIVE" else "MISSED")
            if truth == "partial" and r.get("fake_start") and segs:
                t = (float(r["fake_start"]), float(r["fake_end"]))
                best = max(segs, key=lambda s: overlap(s, t))
                if overlap(best, t) > 0:
                    err = (abs(best[0] - t[0]) + abs(best[1] - t[1])) / 2
                    note += f", timing error {err:.2f} s"
                else:
                    note += ", wrong place"
        seg_txt = ", ".join(f"{a:.1f}-{b:.1f}" for a, b in segs)[:22]
        print(f"{r['file']:28s} {truth:8s} {v:13s} {res['model_version']:10s} {seg_txt:22s} {note}")
        out.append({"file": r["file"], "true_label": truth, "verdict": v, "model": res["model_version"],
                    "segments": seg_txt, "timing_error_s": "" if err is None else round(err, 2),
                    "note": note, "source": r.get("source", "")})

    def count(lbl, verdicts):
        sub = [o for o in out if o["true_label"] == lbl]
        return sum(o["verdict"] in verdicts for o in sub), len(sub)

    print("\nSUMMARY")
    for lbl, name in (("genuine", "Genuine"), ("fake", "Fully fake"), ("partial", "Spliced (partial fake)")):
        n_all = count(lbl, ("GENUINE", "SUSPICIOUS", "INCONCLUSIVE"))[1]
        if not n_all:
            continue
        s, _ = count(lbl, ("SUSPICIOUS",))
        g, _ = count(lbl, ("GENUINE",))
        i, _ = count(lbl, ("INCONCLUSIVE",))
        print(f"  {name:24s} n={n_all:3d}   SUSPICIOUS {s:3d}   GENUINE {g:3d}   INCONCLUSIVE {i:3d}")
    errs = [o["timing_error_s"] for o in out if o["timing_error_s"] != ""]
    if errs:
        print(f"  Average timing error on found splices: {sum(errs) / len(errs):.2f} s ({len(errs)} clips)")
    decided = [o for o in out if o["verdict"] != "INCONCLUSIVE"]
    correct = sum((o["verdict"] == "GENUINE") == (o["true_label"] == "genuine") for o in decided)
    if decided:
        print(f"  Accuracy on decided clips: {correct}/{len(decided)} = {correct / len(decided):.0%}   "
              f"(inconclusive: {len(out) - len(decided)}/{len(out)})")
    name = os.path.basename(os.path.normpath(folder))
    res_path = os.path.join(ROOT, "results", f"check_{name}.csv")
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(res_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nSaved {res_path}")


if __name__ == "__main__":
    main()
