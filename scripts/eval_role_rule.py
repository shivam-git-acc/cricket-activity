"""Check the striker / non-striker rule on public YOLO datasets that label the two separately.

Only images with exactly one striker and one non-striker are used. The rule: the batter whose box
bottom is higher in the image is the striker; if there is a wicketkeeper, being closer to them adds 0.5.

Usage:
    python scripts/eval_role_rule.py --datasets data/datasets/rf_* --out outputs/metrics/role_rule_eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

STRIKER = {"batsman", "batter", "striker", "stiker"}
NON_STRIKER = {"nonstriker", "non_striker", "non-striker", "non-stiker"}
KEEPER = {"wicketkeeper", "wicket_keeper", "wicket-keeper", "wicket keeper", "keeper"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/metrics/role_rule_eval.json"))
    args = ap.parse_args()
    n = foot = rule = 0
    for ds in args.datasets:
        if not (ds / "data.yaml").exists():
            continue
        names = yaml.safe_load((ds / "data.yaml").read_text())["names"]
        names = {int(k): str(v).strip().lower() for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
        for lf in sorted(ds.rglob("labels/*.txt")):
            s, ns, wk = [], [], []
            for line in lf.read_text().splitlines():
                p = line.split()
                if len(p) != 5:      # skip segmentation polygons
                    continue
                name, (cx, cy, _, h) = names.get(int(p[0])), map(float, p[1:])
                for group, box in ((STRIKER, s), (NON_STRIKER, ns), (KEEPER, wk)):
                    if name in group:
                        box.append(np.array([cx, cy + h / 2]))
            if len(s) != 1 or len(ns) != 1:
                continue
            n += 1
            foot_ok = s[0][1] < ns[0][1]
            score = np.sign(ns[0][1] - s[0][1])     # > 0: the true striker is chosen
            if wk:
                score += 0.5 * np.sign(np.linalg.norm(ns[0] - wk[0]) - np.linalg.norm(s[0] - wk[0]))
            foot += foot_ok
            rule += score > 0
    res = {"images": n, "foot_y_only_accuracy": round(foot / n, 4) if n else None,
           "rule_accuracy": round(rule / n, 4) if n else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
