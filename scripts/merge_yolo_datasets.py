"""Merge several YOLO-format datasets (e.g. Roboflow "YOLOv8" exports) into one,
remapping class names onto the detector classes in configs/label_map.yaml.

Each source dir must contain a data.yaml with `names` and train/valid/test image
folders (Roboflow layout: <split>/images, <split>/labels). Sources keep their own
train/val/test split, so nothing leaks between them. Our own hand-corrected frames
(from scripts/prelabel_frames.py) can be added as another source; give them
--split-by-clip so frames from one clip never end up in different splits.

Usage:
    python scripts/merge_yolo_datasets.py \
        --sources data/datasets/rf_players1 data/datasets/rf_players2 \
        --out data/datasets/roles
"""
from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import yaml

SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def norm(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def load_names(src: Path) -> list[str]:
    cfg = yaml.safe_load(open(src / "data.yaml"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return [norm(n) for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/datasets/roles"))
    ap.add_argument("--label-map", type=Path, default=Path("configs/label_map.yaml"))
    args = ap.parse_args()

    lm = yaml.safe_load(open(args.label_map))
    targets = lm["detector_classes"]
    t_idx = {n: i for i, n in enumerate(targets)}
    mapping = {norm(k): v for k, v in lm["map"].items()}

    if args.out.exists():
        shutil.rmtree(args.out)
    stats = Counter()
    for src in args.sources:
        names = load_names(src)
        remap = {i: t_idx[mapping[n]] for i, n in enumerate(names) if n in mapping}
        dropped = [n for n in names if n not in mapping]
        print(f"{src.name}: classes={names}")
        if dropped:
            print(f"  dropping: {dropped}")
        for split_dir in src.iterdir():
            split = SPLIT_ALIASES.get(split_dir.name)
            if not split or not (split_dir / "images").is_dir():
                continue
            out_img = args.out / split / "images"
            out_lbl = args.out / split / "labels"
            out_img.mkdir(parents=True, exist_ok=True)
            out_lbl.mkdir(parents=True, exist_ok=True)
            for img in (split_dir / "images").iterdir():
                if img.suffix.lower() not in IMG_EXT:
                    continue
                lbl = split_dir / "labels" / f"{img.stem}.txt"
                lines = []
                if lbl.exists():
                    for line in lbl.read_text().splitlines():
                        p = line.split()
                        if len(p) < 5:
                            continue
                        c = int(float(p[0]))
                        if c not in remap:
                            continue
                        if len(p) > 5:  # polygon -> bbox
                            xs, ys = [float(v) for v in p[1::2]], [float(v) for v in p[2::2]]
                            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                            p = [p[0], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
                        lines.append(f"{remap[c]} " + " ".join(f"{float(v):.6f}" for v in p[1:5]))
                        stats[(split, targets[remap[c]])] += 1
                stem = f"{src.name}__{img.stem}"
                shutil.copy2(img, out_img / f"{stem}{img.suffix.lower()}")
                (out_lbl / f"{stem}.txt").write_text("\n".join(lines))
                stats[(split, "_images")] += 1

    data_yaml = {
        "path": str(args.out.resolve()),
        "train": "train/images", "val": "val/images",
        "names": {i: n for i, n in enumerate(targets)},
    }
    if (args.out / "test" / "images").is_dir():
        data_yaml["test"] = "test/images"
    yaml.safe_dump(data_yaml, open(args.out / "data.yaml", "w"), sort_keys=False)

    print("\nMerged dataset:", args.out)
    for split in ("train", "val", "test"):
        row = {k[1]: v for k, v in stats.items() if k[0] == split}
        if row:
            print(f"  {split}: {row}")


if __name__ == "__main__":
    main()
