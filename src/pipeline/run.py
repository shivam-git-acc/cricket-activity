"""End-to-end inference: video -> overlaid MP4 + per-frame CSV + JSON.

    python -m src.pipeline.run --video input.mp4 \
        --detector weights/detector.pt --activity weights/activity_classifier.pt \
        --out outputs/demo

Outputs (in --out):
    <name>_annotated.mp4   boxes, role labels + track IDs + confidence, outcome banner
    <name>_frames.csv      one row per detection per frame
    <name>.json            per-frame detections + outcome probs, window predictions, events
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detect.shot_roles import assign_shot_roles  # noqa: E402
from src.detect.shots import CutDetector  # noqa: E402
from src.detect.tracker import PlayerTracker  # noqa: E402
from src.pipeline.activity_infer import ActivityPredictor, anchor_events, events_from_probs  # noqa: E402

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs" / "classes.yaml"))
ROLE_COLORS = {k: tuple(v) for k, v in CFG["role_colors"].items()}
ACT_COLORS = {k: tuple(v) for k, v in CFG["activity_colors"].items()}
ROLE_TEXT = {"striker": "Striker", "non_striker": "Non-Striker", "bowler": "Bowler", "umpire": "Umpire",
             "wicketkeeper": "Keeper", "other": "Other"}


def put_label(img, text, org, color, scale=0.5, thick=1):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    y = max(y, h + 4)
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + b - 2), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0) if lum > 140 else (255, 255, 255), thick, cv2.LINE_AA)


def draw_frame(img, dets, probs, classes, event_active):
    H, W = img.shape[:2]
    s = max(0.45, W / 1600)
    for d in dets:
        c = ROLE_COLORS.get(d.role, (160, 160, 160))
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2 if d.role != "other" else 1)
        put_label(img, f"{ROLE_TEXT[d.role]} #{d.track_id} {d.role_conf:.2f}", (x1, y1 - 2), c, 0.45 * s / 0.6)

    # outcome panel (top-left)
    top = int(probs.argmax())
    label, conf = classes[top], float(probs[top])
    col = ACT_COLORS.get(label, (200, 200, 200))
    panel_w, row_h = int(260 * s / 0.6), int(18 * s / 0.6)
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + row_h * (len(classes) + 2) + 6), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    put_label(img, f"OUTCOME: {label.upper()}  {conf:.2f}", (14, 8 + row_h + 2), col, 0.6 * s / 0.6, 2)
    for i, (cname, p) in enumerate(zip(classes, probs)):
        y = 8 + row_h * (i + 2) + 4
        cv2.putText(img, f"{cname:<7}", (14, y + row_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s / 0.6,
                    (230, 230, 230), 1, cv2.LINE_AA)
        bx = 14 + int(80 * s / 0.6)
        bw = int((panel_w - (bx - 8) - 10) * float(p))
        cv2.rectangle(img, (bx, y + 3), (bx + bw, y + row_h - 3), ACT_COLORS.get(cname, (200, 200, 200)), -1)

    # event highlight: coloured frame border + big banner
    if event_active is not None:
        ecol = ACT_COLORS.get(event_active, (0, 255, 255))
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), ecol, max(4, W // 200))
        text = {"four": "FOUR!", "six": "SIX!", "wide": "WIDE", "legbye": "LEG BYE"}.get(event_active, event_active.upper())
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.6 * s / 0.6, 3)
        put_label(img, text, (W - tw - 30, th + 30), ecol, 1.6 * s / 0.6, 3)

    # role legend (bottom-left)
    x = 10
    for r, t in ROLE_TEXT.items():
        put_label(img, t, (x, H - 10), ROLE_COLORS[r], 0.45 * s / 0.6)
        x += int((len(t) * 9 + 18) * s / 0.6)
    return img


def to_h264(src: Path, dst: Path):
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(dst)])
        if r.returncode == 0:
            src.unlink()
            return
    src.rename(dst)


def run(video: str, detector: str, activity: str | None, out_dir: Path, event_conf: float = 0.5,
        imgsz: int = 960, window_s: float = 6.0, crop_detector: str | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(video).stem
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # pass 1: outcome probabilities
    if activity:
        ap = ActivityPredictor(activity, detector=crop_detector or detector)
        classes = ap.classes
        per_frame, windows = ap.predict_video(video, window_s=window_s)
    else:
        classes = CFG["activities"]
        per_frame = np.zeros((n, len(classes)), np.float32)
        per_frame[:, 0] = 1.0
        windows = []
    events = anchor_events(events_from_probs(per_frame, classes, fps, min_conf=event_conf), windows, fps)
    event_at = {}
    for e in events:
        for f in range(e["start_frame"], e["end_frame"] + 1):
            event_at[f] = e["label"]

    # pass 2: detection + tracking, then one role per player per camera shot
    tracker = PlayerTracker(detector, imgsz=imgsz)
    is_cut, cuts, all_dets = CutDetector(), [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if is_cut(frame):       # new camera shot: old tracks and roles no longer apply
            tracker.reset()
            cuts.append(len(all_dets))
        all_dets.append(tracker(frame))
    cap.release()
    assign_shot_roles(all_dets, cuts, fps)

    # pass 3: render and write the tables
    cap = cv2.VideoCapture(video)
    tmp = out_dir / f"{name}_tmp.mp4"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    csv_f = open(out_dir / f"{name}_frames.csv", "w", newline="")
    cw = csv.writer(csv_f)
    cw.writerow(["frame", "time_s", "track_id", "role", "role_conf", "det_class", "det_conf",
                 "x1", "y1", "x2", "y2", "activity", "activity_conf", "event"])
    frames_json = []
    for i, dets in enumerate(all_dets):
        ok, frame = cap.read()
        if not ok:
            break
        probs = per_frame[min(i, len(per_frame) - 1)] if len(per_frame) else np.eye(len(classes))[0]
        act, act_conf = classes[int(probs.argmax())], float(probs.max())
        ev = event_at.get(i)
        for d in dets:
            cw.writerow([i, round(i / fps, 3), d.track_id, d.role, d.role_conf, d.det_class, round(d.conf, 3),
                         *[round(v, 1) for v in d.box], act, round(act_conf, 4), ev or ""])
        frames_json.append({
            "frame": i, "time_s": round(i / fps, 3),
            "activity": {"label": act, "confidence": round(act_conf, 4),
                         "probs": {c: round(float(p), 4) for c, p in zip(classes, probs)}},
            "event": ev,
            "detections": [{"track_id": d.track_id, "role": d.role, "role_conf": d.role_conf,
                            "det_class": d.det_class, "det_conf": round(d.conf, 3),
                            "bbox_xyxy": [round(v, 1) for v in d.box]} for d in dets],
        })
        writer.write(draw_frame(frame, dets, probs, classes, ev))
    cap.release()
    writer.release()
    csv_f.close()
    to_h264(tmp, out_dir / f"{name}_annotated.mp4")

    video_probs = per_frame.mean(0) if len(per_frame) else None
    summary = {
        "video": str(video), "fps": fps, "width": W, "height": H, "n_frames": len(frames_json), "camera_cuts": len(cuts),
        "classes": classes,
        "video_level_outcome": None if video_probs is None else {
            "label": classes[int(video_probs.argmax())], "confidence": round(float(video_probs.max()), 4),
            "probs": {c: round(float(p), 4) for c, p in zip(classes, video_probs)}},
        "events": events, "windows": windows, "frames": frames_json,
    }
    json.dump(summary, open(out_dir / f"{name}.json", "w"))
    print(f"{name}: {len(frames_json)} frames, events={[(e['label'], e['start_s'], e['end_s']) for e in events]}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, nargs="+")
    ap.add_argument("--detector", required=True)
    ap.add_argument("--activity", default=None)
    ap.add_argument("--crop-detector", default=str(Path(__file__).resolve().parents[2] / "weights/detector_round1.pt"),
                    help="detector for the outcome model's close-ups; must be the one it was trained with")
    ap.add_argument("--out", type=Path, default=Path("outputs/demo"))
    ap.add_argument("--event-conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--window", type=float, default=6.0)
    args = ap.parse_args()
    for v in args.video:
        run(v, args.detector, args.activity, args.out, args.event_conf, args.imgsz, args.window, args.crop_detector)


if __name__ == "__main__":
    main()
