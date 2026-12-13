"""Find and label delivery clips automatically, so no one has to scrub videos by hand.

Pipeline per source video:
  1. Find videos: YouTube search queries (yt-dlp "ytsearchN:") or explicit URLs, from
     configs/auto_sources.yaml.
  2. Download (<=720p) into data/raw/ (same cache prepare_clips.py uses).
  3. Find deliveries: detect shot cuts (HSV-histogram change) and the standard
     end-on "pitch view" camera (green outfield with a tan pitch strip in the centre).
     Each pitch-view shot starts one delivery. The clip runs until the next
     delivery starts, capped at --max-len seconds.
  4. Label each delivery:
       * mode "compilation" (e.g. "all sixes of ..."): the label comes from the source.
       * mode "captions" (normal match highlights): YouTube auto-captions of the
         commentary are searched for "six", "four", "boundary", "wide", "leg bye"
         inside the clip window. If none is found, the label is "normal".
       * mode "mine" (rare events in long videos): captions are searched for the label's
         keyword and only a short section around each hit is downloaded.
  5. Write data/clips_auto.csv (same columns as clips.csv) and contact sheets
     data/review/<label>_<n>.jpg (4 thumbnails per clip, with clip_id). Scan them
     and delete wrong rows, or set label=drop.

Then:  python scripts/prepare_clips.py --csv data/clips_auto.csv --out data --frames

Usage:
    python scripts/auto_clips.py --config configs/auto_sources.yaml --out data
    python scripts/auto_clips.py --debug-video some.mp4   # print the pitch/cut timeline
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_clips import download, video_key  # noqa: E402

KEYWORDS = [  # checked in this order; first hit wins
    # auto-captions write "leg bye" as "leg by", "leg bys" or "leg buys"
    ("legbye", re.compile(r"\bleg[\s-]?(?:byes?|bys?|buys?)\b", re.I)),
    ("wide", re.compile(r"\bwide\b|\bwided\b", re.I)),
    ("six", re.compile(r"\bsix\b|\bsixer\b|\bmaximum\b|\bover the rope", re.I)),
    ("four", re.compile(r"\bfour\b|\bboundary\b|\bfour runs\b", re.I)),
]


# ---------------------------------------------------------------- discovery
def search(query: str, n: int, max_dur: int) -> list[tuple[str, str]]:
    cmd = [sys.executable, "-m", "yt_dlp", "--flat-playlist", "--quiet", "--no-warnings",
           "--print", "%(id)s\t%(duration)s\t%(title)s", f"ytsearch{n}:{query}"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    res = []
    for line in out.strip().splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        vid, dur, title = parts
        try:
            if dur not in ("NA", "None") and float(dur) > max_dur:
                continue
        except ValueError:
            pass
        res.append((f"https://www.youtube.com/watch?v={vid}", title))
    return res


def fetch_captions(url: str, dest_stem: Path) -> list[tuple[float, float, str]]:
    vtts = list(dest_stem.parent.glob(dest_stem.name + "*.vtt"))
    if not vtts:
        subprocess.run([sys.executable, "-m", "yt_dlp", "--skip-download", "--write-auto-subs",
                        "--write-subs", "--sub-langs", "en-orig,en-GB,en", "--sub-format", "vtt",
                        "--sleep-subtitles", "4", "--quiet", "--no-warnings", "-o", str(dest_stem), url])
        vtts = list(dest_stem.parent.glob(dest_stem.name + "*.vtt"))
    if not vtts:
        return []
    cues, ts = [], re.compile(r"(\d+):(\d+):(\d+\.\d+)\s+-->\s+(\d+):(\d+):(\d+\.\d+)")
    cur = None
    for line in open(vtts[0], encoding="utf-8", errors="ignore"):
        m = ts.search(line)
        if m:
            h1, m1, s1, h2, m2, s2 = m.groups()
            cur = [int(h1) * 3600 + int(m1) * 60 + float(s1), int(h2) * 3600 + int(m2) * 60 + float(s2), ""]
            cues.append(cur)
        elif cur is not None and line.strip():
            cur[2] += " " + re.sub(r"<[^>]+>", "", line.strip())
    return [(a, b, t) for a, b, t in cues]


# ---------------------------------------------------------------- vision
def pitch_view_score(frame: np.ndarray) -> float:
    """~1 for the end-on main camera: green field with a tan pitch strip in the centre."""
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 30) & (h <= 90) & (s > 40) & (v > 40)
    tan = (h >= 8) & (h < 30) & (s > 25) & (s < 190) & (v > 90)
    centre = tan[27:85, 64:96].mean()                                   # middle strip
    sides = np.concatenate([tan[27:85, :36], tan[27:85, -36:]], 1).mean()
    g = green.mean()
    score = min(g / 0.35, 1) * min(centre / 0.3, 1) * (1 - min(sides / 0.15, 1))
    return float(score)


def timeline(path: str, fps: float = 5.0):
    cap = cv2.VideoCapture(path)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(vfps / fps)))
    times, scores, cuts = [], [], []
    prev_hist, i = None, 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            cut = prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.45
            prev_hist = hist
            times.append(i / vfps)
            scores.append(pitch_view_score(frame))
            cuts.append(cut)
        i += 1
    cap.release()
    return np.array(times), np.array(scores), np.array(cuts), i / vfps


def find_deliveries(times, scores, cuts, duration, min_shot=1.0, thr=0.5, max_len=12.0, min_len=4.0,
                    min_gap=8.0):
    """Return [(start, end)] seconds. A delivery = a shot whose first `min_shot` seconds are pitch-view."""
    if len(times) == 0:
        return []
    shot_starts = [0] + [k for k in range(1, len(cuts)) if cuts[k]]
    starts = []
    dt = times[1] - times[0] if len(times) > 1 else 0.2
    w = max(1, int(round(min_shot / dt)))
    for k in shot_starts:
        seg = scores[k:k + w]
        if len(seg) >= w * 0.8 and (seg > thr).mean() >= 0.7:
            t = float(times[k])
            if not starts or t - starts[-1] >= min_gap:   # skip replays/re-cuts of the same ball
                starts.append(t)
    out = []
    for j, s in enumerate(starts):
        nxt = starts[j + 1] if j + 1 < len(starts) else duration
        e = min(s + max_len, nxt - 0.2, duration)
        if e - s >= min_len:
            out.append((max(0.0, s - 0.5), e))
    return out


def label_from_captions(cues, s, e, tail=3.0) -> str:
    text = " ".join(t for a, b, t in cues if b >= s and a <= e + tail)
    for lab, rx in KEYWORDS:
        if rx.search(text):
            return lab
    return "normal"


def contact_sheet(rows, raw_dir: Path, out_path: Path):
    tiles = []
    for r in rows:
        cap = cv2.VideoCapture(r["source_url"] if r.get("_local")
                               else str(raw_dir / f"{video_key(r['source_url'])}.mp4"))
        s, e = r["_s"], r["_e"]
        strip = []
        for t in np.linspace(s + 0.5, e - 0.3, 4):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, f = cap.read()
            strip.append(cv2.resize(f, (192, 108)) if ok else np.zeros((108, 192, 3), np.uint8))
        cap.release()
        row = np.concatenate(strip, 1)
        cv2.putText(row, f"{r['clip_id']} {r['label']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(row)
    if tiles:
        cv2.imwrite(str(out_path), np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 80])


def mine_sections(url: str, cues, label: str, out_dir: Path, before: float = 10.0, after: float = 3.0,
                  max_hits: int = 10) -> list[dict]:
    """Caption-mining for rare events (e.g. leg byes) in LONG videos: find the keyword in the commentary
    captions and download only a short section around it (no full-video download)."""
    rx = dict(KEYWORDS)[label]
    hits = []
    for i, (a, b, text) in enumerate(cues):
        if i + 1 < len(cues):  # a phrase can be split over two captions
            text = text + " " + cues[i + 1][2].strip()
        if rx.search(text) and (not hits or a - hits[-1] > 20):
            hits.append(a)
    rows = []
    vid = re.sub(r".*v=", "", url)[:11]
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in hits[:max_hits]:
        s0, s1 = max(0.0, t - before), t + after
        dest = out_dir / f"{vid}_{int(t)}.mp4"
        if not dest.exists():
            subprocess.run([sys.executable, "-m", "yt_dlp", "--quiet", "--no-warnings",
                            "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]/b",
                            "--merge-output-format", "mp4", "--download-sections", f"*{s0:.1f}-{s1:.1f}",
                            "--force-keyframes-at-cuts", "-o", str(dest), url])
        if dest.exists():
            rows.append({"source_url": str(dest.resolve()), "match_id": f"yt_{vid}", "start_time": "0",
                         "end_time": f"{s1 - s0 - 0.1:.2f}", "label": label,
                         "notes": f"auto:mine t={t:.0f}s {url}", "_s": 0.0, "_e": s1 - s0 - 0.1, "_local": True})
    return rows


def fmt(t: float) -> str:
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/auto_sources.yaml"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--max-len", type=float, default=12.0)
    ap.add_argument("--per-source-max", type=int, default=25, help="max clips kept per video")
    ap.add_argument("--debug-video", default=None)
    ap.add_argument("--only-modes", nargs="+", default=None, help="run only sources with these modes")
    ap.add_argument("--csv-name", default="clips_auto.csv")
    ap.add_argument("--id-prefix", default="a")
    args = ap.parse_args()

    if args.debug_video:
        t, s, c, d = timeline(args.debug_video)
        for ti, si, ci in zip(t, s, c):
            print(f"{ti:7.1f}s pitch={si:.2f}{'  CUT' if ci else ''}")
        print("deliveries:", [(round(a, 1), round(b, 1)) for a, b in find_deliveries(t, s, c, d, max_len=args.max_len)])
        return

    cfg = yaml.safe_load(open(args.config))
    raw_dir = args.out / "raw"
    review = args.out / "review"
    raw_dir.mkdir(parents=True, exist_ok=True)
    review.mkdir(parents=True, exist_ok=True)
    max_dur = cfg.get("max_video_minutes", 20) * 60

    sources = []  # (url, title, mode, label)
    for src in cfg["sources"]:
        mode, label = src["mode"], src.get("label")
        if args.only_modes and mode not in args.only_modes:
            continue
        src_max = src.get("max_video_minutes", max_dur / 60) * 60
        for u in src.get("urls", []):
            sources.append((u, "", mode, label))
        title_rx = re.compile(src["title_must_match"], re.I) if src.get("title_must_match") else None
        for q in src.get("queries", []):
            for u, title in search(q, src.get("results", 5), src_max):
                if title_rx and not title_rx.search(title):
                    print(f"  skip (title): {title}")
                    continue
                sources.append((u, title, mode, label))
    seen, uniq = set(), []
    for s in sources:
        key = (s[0], s[3]) if s[2] == "mine" else s[0]  # one video can be mined for several labels
        if key not in seen:
            seen.add(key)
            uniq.append(s)
    print(f"{len(uniq)} source videos")

    rows, n = [], 0
    for url, title, mode, label in uniq:
        print(f"- [{mode}:{label or 'auto'}] {title or url}")
        if mode == "mine":
            cues = fetch_captions(url, raw_dir / video_key(url))
            mined = mine_sections(url, cues, label, raw_dir / "mined")
            for r in mined:
                n += 1
                r["clip_id"] = f"{args.id_prefix}{n:04d}"
                rows.append(r)
            print(f"  {len(cues)} caption cues, {len(mined)} sections")
            continue
        vpath = raw_dir / f"{video_key(url)}.mp4"
        if not download(url, vpath):
            print("  download failed")
            continue
        cues = fetch_captions(url, raw_dir / video_key(url)) if mode == "captions" else []
        if mode == "captions" and not cues:
            print("  no captions, skipping")
            continue
        t, s, c, d = timeline(str(vpath))
        dels = find_deliveries(t, s, c, d, max_len=args.max_len)[: args.per_source_max]
        vid = re.sub(r".*v=", "", url)[:11]
        for a, b in dels:
            lab = label if mode == "compilation" else label_from_captions(cues, a, b)
            n += 1
            rows.append({"clip_id": f"{args.id_prefix}{n:04d}", "source_url": url, "match_id": f"yt_{vid}",
                         "start_time": fmt(a), "end_time": fmt(b), "label": lab,
                         "notes": f"auto:{mode}", "_s": a, "_e": b})
        print(f"  {len(dels)} deliveries")

    cols = ["clip_id", "source_url", "match_id", "start_time", "end_time", "label", "notes"]
    with open(args.out / args.csv_name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print("labels:", dict(Counter(r["label"] for r in rows)))
    for lab in sorted({r["label"] for r in rows}):
        lr = [r for r in rows if r["label"] == lab]
        for k in range(0, len(lr), 30):
            contact_sheet(lr[k:k + 30], raw_dir, review / f"{args.id_prefix}_{lab}_{k // 30}.jpg")
    print(f"wrote {args.out / args.csv_name}; review sheets in {review}/")


if __name__ == "__main__":
    main()
