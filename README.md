# Cricket Activity Tagger

Detects and tracks people in cricket broadcast footage, assigns roles
(striker, non-striker, bowler, umpire, wicketkeeper, other), and classifies the
delivery outcome (normal, wide, leg bye, four, six). The output is an
MP4 with overlays plus per-frame CSV/JSON annotations.

Full write-up: [REPORT.md](REPORT.md). Demo videos with their CSV and JSON files: `outputs/demo/`.

## Results
| model | result |
|---|---|
| Player detector (YOLO11m, 5 classes) | mAP50 96.6%, mAP50-95 82.6% on 424 test images |
| Delivery outcome (5 classes) | 80.5% on 87 test clips, 76.6% in 5-fold cross-validation by match |
| Delivery outcome, requested classes only | 73.7% on 57 test clips |

Leg byes are the weakest class, with 31 clips in total. See the report for the limits of these numbers.

## Setup
```bash
pip install -r requirements.txt   # also needs ffmpeg on PATH
```

## 1. Build the clip dataset
**Automatic (recommended):** `scripts/auto_clips.py` searches YouTube using
`configs/auto_sources.yaml` and splits each video into deliveries by finding shot
cuts and the end-on pitch camera. It labels each delivery from the source
(single-outcome compilations) or from the commentary captions (normal
highlights). It writes `data/clips_auto.csv` plus contact sheets in
`data/review/` for a quick manual check.
```bash
python scripts/auto_clips.py --config configs/auto_sources.yaml --out data
# look through data/review/*.jpg and set label=drop on any wrong rows in data/clips_auto.csv
python scripts/prepare_clips.py --csv data/clips_auto.csv --out data --frames --fps 5
```
**Extra wides and normal balls from Kaggle:** download
[this dataset](https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls)
and add its clips to the list before running `prepare_clips.py`. Mirrored copies are skipped.
```bash
python scripts/folder_to_csv.py --root <unzipped_dataset> --map legalballs=normal wideballs=wide lbw=drop noballs=drop --prefix kgw --append-to data/clips_auto.csv
```
**Manual:**
1. Add one row per delivery to `data/clips.csv`
   (`clip_id,source_url,match_id,start_time,end_time,label,notes`;
   label is one of `normal|wide|legbye|four|six`).
2. Run:
```bash
python scripts/prepare_clips.py --csv data/clips.csv --out data --frames --fps 5
```
This downloads the sources, cuts the clips into `data/clips/<label>/`,
writes `data/manifest.csv` and builds match-level folds in `data/splits.csv`.
The raw footage is not redistributed (see `.gitignore`). Only the clip
list with source URLs and timestamps is committed.

## 2. Train the player detector (Kaggle: notebooks `01` and `04`)
Downloads public Roboflow Universe cricket datasets, remaps their classes to
`batter / wicketkeeper / umpire / other / bowler` (`configs/label_map.yaml`), merges them
(`scripts/merge_yolo_datasets.py`) and fine-tunes YOLO11m from COCO weights.
Round 1 (`01_train_detector.ipynb`) had the bowler inside `other`. Round 2 (`04_train_detector_bowler.ipynb`) starts
from the round 1 weights, makes the bowler its own class and adds images of signalling umpires.
Optional next round: pre-label frames from our own clips
(`scripts/prelabel_frames.py`), correct them in Roboflow/CVAT, and retrain.

Roles are produced by `src/detect/shot_roles.py` on top of ByteTrack tracks.
Each player gets one role per camera shot, from all the frames in that shot, with
at most 2 batters, 1 keeper, 1 bowler and 2 umpires on screen together. The batters are split into
striker and non-striker using pitch geometry (far end and next to the keeper = striker).
If the umpire stands beyond both batters, the camera is behind the striker and the
rule is reversed. Tracks and roles reset at camera cuts (`src/detect/shots.py`).

## 3. Train the outcome classifier (Kaggle: `notebooks/02_train_activity.ipynb`)
```bash
python scripts/extract_activity_features.py --data data --crop-detector weights/detector_round1.pt --features-dir features_crops --t 24 --views 6
python scripts/train_activity.py --data data --features-dir features_crops --model gated --ensemble 3 --out outputs
```
Each clip is sampled to 24 frames. Every frame gets a frozen DINOv2-small embedding, 10 umpire-signal
features from YOLO11-pose, and embeddings of umpire and striker close-ups found by our detector. A learned
gate decides how much of each close-up to use. A small temporal model (1D conv + BiGRU + attention pooling)
then classifies `normal / wide / legbye / four / six`. We report 5-fold cross-validation (split by match) and
a final held-out test fold. The notebook trains the first version and its ablation, then the final model.

## 4. Run the pipeline
```bash
python -m src.pipeline.run --video path/to/clip.mp4 \
  --detector weights/detector.pt --activity weights/activity_classifier.pt --out outputs/demo
```
`detector.pt` (round 2) draws the boxes and roles. The outcome model uses close-ups from `weights/detector_round1.pt`,
the detector it was trained with (`--crop-detector`, set by default).

This writes `<name>_annotated.mp4`, `<name>_frames.csv` (one row per
detection per frame) and `<name>.json` (per-frame detections and outcome
probabilities, window predictions and detected events). Videos up to 12 s
are classified as one delivery. Longer videos use a 6 s sliding window.
The event banner starts near the frame the classifier relied on most, which is an estimate.

## 5. Rebuild the report tables
```bash
python scripts/make_report_tables.py --data data --metrics outputs/metrics
python scripts/pose_signal_stats.py --data data --out outputs/metrics/pose_signal_stats.md
```
