"""Pre-label frames from our own clips so they only need correcting, not drawing.

Samples frames from data/frames/<clip_id>/, runs a YOLO model, and writes a
YOLO-format dataset (train/valid/test, following data/splits.csv so frames of
one match never cross splits). Upload the folder to Roboflow or CVAT, fix the
boxes/classes, export as YOLOv8, then merge it with scripts/merge_yolo_datasets.py.

Two modes:
  * --model yolo11m.pt (COCO): every person becomes "other"; you relabel
    batters / keeper / umpires.  Use this before any fine-tuning.
  * --model runs/detect/roles_v1/weights/best.pt: uses the detector trained on
    public data; most labels are already right, so correction is fast.

Usage:
    python scripts/prelabel_frames.py --model runs/detect/roles_v1/weights/best.pt \
        --frames data/frames --splits data/splits.csv --per-clip 3 --out data/datasets/own_prelabel
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

DETECTOR_CLASSES = ["batter", "wicketkeeper", "umpire", "other"]
SPLIT_DIR = {"train": "train", "val": "valid", "test": "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--frames", type=Path, default=Path("data/frames"))
    ap.add_argument("--splits", type=Path, default=Path("data/splits.csv"))
    ap.add_argument("--per-clip", type=int, default=3, help="frames sampled per clip")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=Path("data/datasets/own_prelabel"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    split_of = {}
    if args.splits.exists():
        with open(args.splits) as f:
            split_of = {r["clip_id"]: r["split"] for r in csv.DictReader(f)}

    model = YOLO(args.model)
    names = {i: n.lower() for i, n in model.names.items()}
    coco_mode = "person" in names.values()
    rng = random.Random(args.seed)

    if args.out.exists():
        shutil.rmtree(args.out)
    n = 0
    for clip_dir in sorted(p for p in args.frames.iterdir() if p.is_dir()):
        frames = sorted(clip_dir.glob("*.jpg"))
        if not frames:
            continue
        # sample spread across the clip (start of delivery matters most for roles)
        k = min(args.per_clip, len(frames))
        idx = sorted(rng.sample(range(len(frames)), k))
        split = SPLIT_DIR[split_of.get(clip_dir.name, "train")]
        img_out, lbl_out = args.out / split / "images", args.out / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for i in idx:
            fr = frames[i]
            res = model.predict(str(fr), conf=args.conf, verbose=False)[0]
            lines = []
            for b in res.boxes:
                cname = names[int(b.cls)]
                if coco_mode:
                    if cname != "person":
                        continue
                    cid = DETECTOR_CLASSES.index("other")
                else:
                    if cname not in DETECTOR_CLASSES:
                        continue
                    cid = DETECTOR_CLASSES.index(cname)
                x, y, w, h = b.xywhn[0].tolist()
                lines.append(f"{cid} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            stem = f"{clip_dir.name}_{fr.stem}"
            shutil.copy2(fr, img_out / f"{stem}.jpg")
            (lbl_out / f"{stem}.txt").write_text("\n".join(lines))
            n += 1

    yaml.safe_dump({"train": "train/images", "val": "valid/images", "test": "test/images",
                    "nc": len(DETECTOR_CLASSES), "names": DETECTOR_CLASSES},
                   open(args.out / "data.yaml", "w"), sort_keys=False)
    print(f"Pre-labelled {n} frames -> {args.out}")


if __name__ == "__main__":
    main()
