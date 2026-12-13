"""Turn a folder-per-class video dataset (e.g. from Kaggle) into rows for prepare_clips.py.

Example: the Kaggle set shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls has
one sub-folder per delivery type. Each file becomes one clip row whose source_url is the
local file path, which prepare_clips.py uses in place instead of downloading.

Mirrored copies (file names containing "mirr") are skipped by default: a ball and its
mirror image in different folds would leak test data into training. With --keep-mirrored
both copies share one match_id, so they still land in the same fold.

Usage:
    python scripts/folder_to_csv.py --root <dataset> \
        --map legalballs=normal wideballs=wide lbw=drop noballs=drop \
        --prefix kgw --append-to data/clips_auto.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
from collections import Counter
from pathlib import Path

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg"}
COLS = ["clip_id", "source_url", "match_id", "start_time", "end_time", "label", "notes"]


def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True).stdout
    try:
        return float(out.strip())
    except ValueError:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--map", nargs="+", required=True, metavar="FOLDER=LABEL", help="label 'drop' skips the folder")
    ap.add_argument("--prefix", default="kg")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--append-to", type=Path)
    ap.add_argument("--max-per-class", type=int, default=0, help="0 = no limit")
    ap.add_argument("--keep-mirrored", action="store_true")
    ap.add_argument("--force-test", action="store_true", help="mark rows as held-out test only")
    args = ap.parse_args()
    if not (args.out or args.append_to):
        ap.error("give --out or --append-to")
    if any("=" not in m for m in args.map):
        ap.error("--map entries must look like folder=label")
    mapping = {norm(k): v for k, v in (m.split("=", 1) for m in args.map)}

    rows, counts, groups, n = [], Counter(), set(), 0
    for f in sorted(args.root.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in VIDEO_EXT:
            continue
        rel = f.relative_to(args.root).parts
        label = next((mapping[norm(p)] for p in rel[:-1] if norm(p) in mapping), None)
        if label is None or label == "drop":
            continue
        if not args.keep_mirrored and re.search(r"_?mirr", f.stem, re.I):
            continue
        if args.max_per_class and counts[label] >= args.max_per_class:
            continue
        d = duration(f)
        if d < 1.0:
            print(f"  skip (too short or unreadable): {'/'.join(rel)}")
            continue
        group = re.sub(r"_?mirr.*$", "", f.stem, flags=re.I)
        match_id = f"{args.prefix}_{re.sub(r'[^A-Za-z0-9]+', '_', group)}"
        n += 1
        rows.append({"clip_id": f"{args.prefix}{n:04d}", "source_url": str(f.resolve()), "match_id": match_id,
                     "start_time": "0", "end_time": f"{d - 0.05:.2f}", "label": label,
                     "notes": f"{args.prefix}:{'/'.join(rel)}" + (" force:test" if args.force_test else "")})
        counts[label] += 1
        groups.add(match_id)

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
    if args.append_to:
        with open(args.append_to, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=COLS).writerows(rows)
    print(f"{len(rows)} clips: {dict(counts)}; {len(groups)} groups")


if __name__ == "__main__":
    main()
