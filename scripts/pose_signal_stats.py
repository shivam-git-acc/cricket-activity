"""How often is each umpire signal visible in the v1 pose features, per class?

Reads data/features/<clip_id>.npy (view 0, last 10 dims = pose signal) and prints a Markdown table.

Usage:
    python scripts/pose_signal_stats.py --data data --out outputs/metrics/pose_signal_stats.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["normal", "wide", "legbye", "four", "six"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--features", type=Path, default=None, help="default: <data>/features")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    fdir = args.features or args.data / "features"
    rows = []
    for r in pd.read_csv(args.data / "manifest.csv").itertuples():
        s = np.load(fdir / f"{r.clip_id}.npy")[0, :, -10:].astype(np.float32)
        seen = (s[:, :7] != 0).any(1)
        rows.append({"label": r.label, "clips": 1, "person_with_keypoints": seen.any(),
                     "frames_with_person": seen.sum(), "wide_pose": (s[:, 8] > 0.5).any(),
                     "arms_up": (s[:, 9] > 0.5).any(),
                     "legbye_tap": (seen & (s[:, 6] > -0.3) & (s[:, 7] > -0.6)).any()})
    df = pd.DataFrame(rows)
    n = df.groupby("label")["clips"].sum()
    g = df.drop(columns="clips").astype({c: float for c in df.columns if c not in ("label", "clips")}).groupby("label").mean()
    lines = ["| class | clips | " + " | ".join(g.columns) + " |", "|---" * (len(g.columns) + 2) + "|"]
    for lab in ORDER:
        if lab in g.index:
            lines.append(f"| {lab} | {n[lab]} | " + " | ".join(f"{v:.2f}" for v in g.loc[lab]) + " |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
