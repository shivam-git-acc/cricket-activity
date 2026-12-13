"""Extract per-frame features for every clip in data/manifest.csv.

Saves data/features/<clip_id>.npy with shape [K, T, D]:
  view 0      = deterministic, evenly spaced frames over the whole clip (used for eval)
  views 1..K-1 = jittered frames + random temporal crop (training augmentation)

Usage:
    python scripts/extract_activity_features.py --data data --views 6 --t 16
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.activity.features import ClipFeaturizer, read_frames, sample_indices, video_meta  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--short-views", type=int, default=2,
                    help="extra views of long clips cropped to a short 1.8-3.5 s window from the start, "
                         "so clip length can't be a shortcut")
    ap.add_argument("--t", type=int, default=16)
    ap.add_argument("--no-signal", action="store_true")
    ap.add_argument("--crop-detector", default=None, help="detector weights; adds umpire and striker close-ups")
    ap.add_argument("--features-dir", default="features", help="folder inside --data to write to")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    man = pd.read_csv(args.data / "manifest.csv")
    out_dir = args.data / args.features_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fz = ClipFeaturizer(t=args.t, use_signal=not args.no_signal, crop_detector=args.crop_detector)
    rng = np.random.default_rng(args.seed)
    for r in tqdm(man.itertuples(), total=len(man)):
        dest = out_dir / f"{r.clip_id}.npy"
        if dest.exists():
            continue
        path = str(args.data / r.path)
        n, _ = video_meta(path)
        picks = [sample_indices(n, args.t)]
        for _ in range(args.views - 1):
            crop = (rng.uniform(0, 0.12), rng.uniform(0.88, 1.0))
            picks.append(sample_indices(n, args.t, jitter=True, rng=rng, crop=crop))
        dur = float(r.duration_s)
        if dur > 5.0:
            for _ in range(args.short_views):
                length = rng.uniform(1.8, 3.5)
                picks.append(sample_indices(n, args.t, jitter=True, rng=rng, crop=(0.0, min(1.0, length / dur))))
        # decode the clip once, then hand each view its own frames
        need = sorted({int(i) for p in picks for i in p})
        frames = dict(zip(need, read_frames(path, np.array(need))))
        views = [fz.from_frames([frames[int(i)] for i in p]) for p in picks]
        del frames
        np.save(dest, np.stack(views).astype(np.float16))
    import json
    json.dump({"dim": fz.dim, "t": args.t, "use_signal": not args.no_signal, "views": args.views,
               "use_crops": bool(args.crop_detector)},
              open(out_dir / "_meta.json", "w"))
    print("feature dim:", fz.dim, "->", out_dir)


if __name__ == "__main__":
    main()
