"""Build the report's Markdown tables from the metric files.

Usage:
    python scripts/make_report_tables.py --data data --metrics outputs/metrics
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["normal", "wide", "legbye", "four", "six"]


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|---" * len(head) + "|"] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--metrics", type=Path, default=Path("outputs/metrics"))
    args = ap.parse_args()
    M, out = args.metrics, []

    man = pd.read_csv(args.data / "manifest.csv").merge(pd.read_csv(args.data / "splits.csv"), on="clip_id")
    c = pd.crosstab(man.label, man.split)
    sp = [s for s in ("train", "val", "test") if s in c]
    out += ["### Clips per class and split\n",
            table(["class", *sp, "total"], [[k, *(int(c.loc[k, s]) for s in sp), int(c.loc[k].sum())] for k in ORDER if k in c.index]
                  + [["total", *(int(c[s].sum()) for s in sp), len(man)]])]

    for f in sorted(M.glob("detector_*.json")):
        d = json.loads(f.read_text())
        out += [f"### {f.stem} ({d['split']} split)\n",
                table(["class", "mAP50-95"], [[k, pct(v)] for k, v in d["per_class_mAP50-95"].items()]
                      + [["**all**", pct(d["mAP50-95"])]]),
                f"mAP50 {pct(d['mAP50'])}, precision {pct(d['precision'])}, recall {pct(d['recall'])}\n"]

    pose = json.loads((M / "activity_metrics.json").read_text())
    rows = []
    for name, fn in (("scene + pose + gated close-ups, 24 frames, 3 models (final)", "activity_metrics.json"),
                     ("scene + pose + close-ups concatenated, 24 frames", "activity_metrics_t24_concat_closeups.json"),
                     ("scene + close-ups concatenated, no pose, 24 frames", "activity_metrics_t24_closeups_no_pose.json"),
                     ("scene + pose, 24 frames", "activity_metrics_t24_scene_pose.json"),
                     ("scene only, 24 frames", "activity_metrics_t24_scene_only.json"),
                     ("scene + pose, 16 frames (v1)", "activity_metrics_v1_scene_pose.json"),
                     ("scene only, 16 frames (v1)", "activity_metrics_v1_scene_only.json")):
        if (M / fn).exists():
            d = json.loads((M / fn).read_text())
            cv, te = d["cross_validation"], d["test"]
            rows.append([name, pct(cv["accuracy"]), f"{cv['macro_f1']:.3f}", pct(te["accuracy"]), f"{te['macro_f1']:.3f}"])
    rows.append(["clip length only (baseline)", pct(pose["cross_validation"].get("duration_only_baseline_accuracy")), "–", "–", "–"])
    out += ["### Outcome classifier\n", table(["model", "CV accuracy", "CV macro-F1", "test accuracy", "test macro-F1"], rows)]
    ext = pose["test"].get("external_test_subset")
    if ext:
        out += [f"Clips reserved for testing only: {pct(ext['accuracy'])} of {ext['n']}.\n"]
    for key, title in (("cross_validation", "Cross-validation"), ("test", "Test")):
        pc = pose[key]["per_class"]
        out += [f"### {title}: per class\n",
                table(["class", "precision", "recall", "F1", "clips"],
                      [[k, pct(pc[k]["precision"]), pct(pc[k]["recall"]), f"{pc[k]['f1-score']:.2f}", int(pc[k]["support"])] for k in ORDER])]
    rows = []
    for key, title in (("cross_validation", "CV"), ("test", "test")):
        cm = np.array(pose[key]["confusion_matrix"])
        n = cm[1:].sum()
        boundary = cm[1, 1] + cm[2, 2] + cm[3:, 3:].sum()
        rows.append([title, int(n), pct(np.trace(cm[1:, 1:]) / n), pct(boundary / n), pct(cm[1:, 1:].sum() / n), pct(cm[0, 0] / cm[0].sum())])
    out += ["### Requested classes only (wide, leg bye, four, six)\n",
            table(["set", "clips", "exact class", "with four/six merged", "flagged as some event", "normal kept as normal"], rows),
            "A requested-class clip that is called normal counts as wrong here.\n"]
    if (M / "role_rule_eval.json").exists():
        d = json.loads((M / "role_rule_eval.json").read_text())
        out += ["### Striker / non-striker rule\n", table(["images", "box bottom only", "full rule"],
                                                             [[d["images"], pct(d["foot_y_only_accuracy"]), pct(d["rule_accuracy"])]])]
    text = "\n".join(out)
    (M / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
