"""Download source videos, cut labelled delivery clips, extract frames and build splits.

Input : data/clips.csv  (clip_id,source_url,match_id,start_time,end_time,label,notes)
Output: data/raw/<video_id>.mp4            full source videos (git-ignored)
        data/clips/<label>/<clip_id>.mp4  cut delivery clips (git-ignored)
        data/frames/<clip_id>/%05d.jpg    frames at --fps (optional, for role labelling)
        data/manifest.csv                 one row per clip that was cut successfully
        data/splits.csv                   clip_id -> fold (0..K-1) and split (train/val/test)

Splits are made BY MATCH so the same match never appears in both train and test.

Usage:
    python scripts/prepare_clips.py --csv data/clips.csv --out data
    python scripts/prepare_clips.py --csv data/clips.csv --out data --frames --fps 5
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

VALID_LABELS = {"normal", "wide", "legbye", "four", "six"}


def ts_to_sec(ts: str) -> float:
    """'HH:MM:SS', 'MM:SS', 'SS' or with decimals -> seconds."""
    parts = [float(p) for p in ts.strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def video_key(url: str) -> str:
    return hashlib.md5(url.strip().encode()).hexdigest()[:12]


def read_rows(csv_path: Path) -> list[dict]:
    rows, errors = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            if not r.get("clip_id") or "REPLACE_ME" in r.get("source_url", ""):
                continue
            r["label"] = r["label"].lower().replace(" ", "").replace("_", "")
            if r["label"] in ("drop", "skip", "x", ""):
                continue
            if r["label"] not in VALID_LABELS:
                errors.append(f"line {i}: bad label '{r['label']}'")
                continue
            try:
                s, e = ts_to_sec(r["start_time"]), ts_to_sec(r["end_time"])
            except ValueError:
                errors.append(f"line {i}: bad timestamp")
                continue
            if e <= s:
                errors.append(f"line {i}: end_time <= start_time")
                continue
            r["start_s"], r["end_s"] = s, e
            rows.append(r)
    ids = Counter(r["clip_id"] for r in rows)
    errors += [f"duplicate clip_id {k}" for k, v in ids.items() if v > 1]
    if errors:
        print("CSV problems:\n  " + "\n  ".join(errors))
        sys.exit(1)
    return rows


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]/b",
        "--merge-output-format", "mp4",
        "-o", str(dest),
        "--no-playlist", "--quiet", "--no-warnings",
        url,
    ]
    print(f"  downloading {url}")
    res = subprocess.run(cmd)
    return res.returncode == 0 and dest.exists()


def cut(src: Path, dest: Path, start: float, end: float) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Re-encode for frame-accurate cuts; constant 25 fps, max 720p.
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
        "-vf", "scale='min(1280,iw)':-2,fps=25",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-an",
        str(dest),
    ]
    return subprocess.run(cmd).returncode == 0 and dest.exists()


def extract_frames(clip: Path, out_dir: Path, fps: float) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("*.jpg")):
        return len(list(out_dir.glob("*.jpg")))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip),
           "-vf", f"fps={fps}", "-q:v", "2", str(out_dir / "%05d.jpg")]
    subprocess.run(cmd)
    return len(list(out_dir.glob("*.jpg")))


def make_splits(manifest: list[dict], k: int, seed: int) -> dict[str, tuple[int, str]]:
    """Assign whole matches to K folds, greedily balancing per-label counts.

    Fold 0 = test, fold 1 = val, rest = train (for the single fixed split);
    the fold column is also used for K-fold cross-validation.
    """
    by_match: dict[str, Counter] = defaultdict(Counter)
    for r in manifest:
        if r.get("force_test"):  # external test clips: always fold 0, not balanced
            continue
        by_match[r["match_id"]][r["label"]] += 1
    matches = list(by_match)
    random.Random(seed).shuffle(matches)
    # Big matches first so greedy balancing works better.
    matches.sort(key=lambda m: -sum(by_match[m].values()))
    fold_counts = [Counter() for _ in range(k)]
    match_fold = {}
    for m in matches:
        # pick the fold where adding this match keeps label counts most even
        def cost(f):
            c = fold_counts[f] + by_match[m]
            return sum(v * v for v in c.values())
        f = min(range(k), key=cost)
        match_fold[m] = f
        fold_counts[f] += by_match[m]
    out = {}
    for r in manifest:
        f = 0 if r.get("force_test") else match_fold[r["match_id"]]
        split = "test" if f == 0 else "val" if f == 1 else "train"
        out[r["clip_id"]] = (f, split)
    for f, c in enumerate(fold_counts):
        print(f"  fold {f}: {dict(c)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("data/clips.csv"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--frames", action="store_true", help="also extract frames")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH")

    rows = read_rows(args.csv)
    print(f"{len(rows)} clips in CSV: {dict(Counter(r['label'] for r in rows))}")
    raw_dir, clip_dir, frame_dir = args.out / "raw", args.out / "clips", args.out / "frames"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def src_path(u: str) -> Path:
        # local video files (e.g. a Kaggle dataset) are used in place, no download
        return Path(u) if Path(u).is_file() else raw_dir / f"{video_key(u)}.mp4"

    urls = sorted({r["source_url"] for r in rows})
    ok_urls = set()
    for u in urls:
        if Path(u).is_file() or download(u, raw_dir / f"{video_key(u)}.mp4"):
            ok_urls.add(u)
        else:
            print(f"  FAILED download: {u}")

    manifest = []
    for r in rows:
        if r["source_url"] not in ok_urls:
            continue
        src = src_path(r["source_url"])
        dest = clip_dir / r["label"] / f"{r['clip_id']}.mp4"
        if not cut(src, dest, r["start_s"], r["end_s"]):
            print(f"  FAILED cut: {r['clip_id']}")
            continue
        n_frames = extract_frames(dest, frame_dir / r["clip_id"], args.fps) if args.frames else 0
        manifest.append({
            "clip_id": r["clip_id"], "path": str(dest.relative_to(args.out)),
            "label": r["label"], "match_id": r["match_id"],
            "duration_s": round(r["end_s"] - r["start_s"], 2),
            "is_replay": int("replay" in r.get("notes", "").lower()),
            "n_frames": n_frames,
            "force_test": int("force:test" in r.get("notes", "").lower()),
        })

    if not manifest:
        sys.exit("No clips produced.")
    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)

    n_matches = len({r["match_id"] for r in manifest})
    k = min(args.folds, n_matches)
    if k < args.folds:
        print(f"WARNING: only {n_matches} matches; using {k} folds")
    splits = make_splits(manifest, k, args.seed)
    with open(args.out / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "fold", "split"])
        for cid, (fold, split) in splits.items():
            w.writerow([cid, fold, split])

    print(f"\nDone: {len(manifest)}/{len(rows)} clips -> {clip_dir}")
    print(f"Manifest: {args.out / 'manifest.csv'}   Splits: {args.out / 'splits.csv'}")


if __name__ == "__main__":
    main()
