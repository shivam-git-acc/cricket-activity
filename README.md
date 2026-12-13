<div align="center">

# 🏏 Cricket Activity Tagger

**Shivam Patel** · Roll number **2025202030**

**Watches a cricket broadcast and tells you who is who on the field and what just happened.**

Detects and tracks every player · assigns **Striker / Non-Striker / Bowler / Umpire / Wicketkeeper / Other** ·
classifies each delivery as **Wide · Leg Bye · Four · Six · Normal** · renders an annotated MP4 plus per-frame CSV/JSON

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/Detector-YOLO11m-00FFFF)
![DINOv2](https://img.shields.io/badge/Backbone-DINOv2--small-6C3FC5)
![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-2E8B57)

| 🎯 Detector mAP50 | 🏏 Outcome accuracy (test) | 📈 Macro-F1 (5-fold CV) | 🧍 Striker / non-striker label flips |
|:---:|:---:|:---:|:---:|
| **96.6%** | **80.5%** | **0.748** (from 0.712) | **0** (from 108) |

</div>

---

## 🎬 See it in action

| Four (92% confidence) | Six (93%) | Wide: umpire signal caught (71%) |
|:---:|:---:|:---:|
| ![four](docs/assets/demo_four.gif) | ![six](docs/assets/demo_six.gif) | ![wide](docs/assets/demo_wide.gif) |

Every box shows **role · track ID · confidence**. The panel at the top left shows the live outcome probabilities, and a banner
and coloured border appear when an event is detected. All 10 full demo videos, two per class, are in
[`outputs/demo/`](outputs/demo), each with its `_frames.csv` and `.json`.

<sub>Colours: 🟨 Striker · 🟧 Non-Striker · 🟩 Bowler · ⬜ Umpire · 🟦 Keeper · ⬛ Other. Bowler is an extra role we added; in the assignment's list of roles it belongs to "Other Person".</sub>

---

## 🧠 Architecture

```mermaid
flowchart LR
    V([🎥 Broadcast video]) --> S{{Camera-cut detector}}
    V --> P1

    subgraph P1 [Pass 1 · What happened?]
        direction TB
        F[24 sampled frames] --> D1[DINOv2 scene embedding]
        F --> PO[YOLO11-pose umpire signal, 10-d]
        F --> DET1[Our detector finds umpire + striker]
        DET1 --> CR[Full-res close-ups → DINOv2]
        CR --> G[🔀 Learned per-frame gate]
        D1 --> T[Conv1D ×2 → BiGRU → attention pooling]
        PO --> T
        G --> T
        T --> O[Outcome + key moment]
    end

    subgraph P2 [Pass 2 · Who is who?]
        direction TB
        Y[YOLO11m · 5 classes] --> BT[ByteTrack, reset at cuts]
        BT --> R[🧭 One role per player per shot<br/>vote + field constraints + pitch geometry]
    end

    S --> P2
    O --> REN[🎨 Overlay renderer]
    R --> REN
    REN --> OUT([MP4 · CSV · JSON])
```

### What we built (beyond off-the-shelf models)

| Component | What it does | Why it matters |
|---|---|---|
| **5-source merged detector** | YOLO11m fine-tuned in two rounds on 5+2 public Roboflow datasets, remapped to `batter / keeper / umpire / bowler / other` | Round 2 finds **99%** of signalling umpires vs **29%** before (143 images from the same public dataset as some training images) |
| **Per-shot role solver** (`src/detect/shot_roles.py`) | Reads the whole shot, then gives each track one role using confidence-weighted votes, field constraints (≤2 batters, 1 keeper, 1 bowler, 2 umpires) and pitch geometry. Uses the umpire/bowler end to tell which way the camera faces | Striker/non-striker label flips go from **108 → 0** |
| **Camera-cut detector** (`src/detect/shots.py`) | Histogram + pixel change test that resets tracks at cuts | Stops IDs carrying over to a different person after a detected cut |
| **Gated close-up classifier** (`GatedCloseupClassifier`) | Crops the umpire and striker at full resolution and learns, frame by frame, how much to trust each close-up | With 24 frames and the ensemble: leg-bye recall **35% → 55%**, macro-F1 **0.712 → 0.748** (CV) |
| **Temporal head** | Conv1D + BiGRU + attention over 24 frames, 3-seed ensemble | Attention gives an estimate of *when* the event happens, which places the banner |
| **Data engine** (`scripts/auto_clips.py`) | Finds deliveries in YouTube highlights via shot cuts + pitch-view detection, labels them from compilations or commentary captions, and makes contact sheets for review | 295 labelled clips, split by match |

---

## 📊 Results

### Player detection: 424 held-out test images

| Class | mAP50-95 |
|---|:---:|
| Batter | 82.7% |
| Wicketkeeper | 78.2% |
| Umpire | 86.5% |
| Bowler | 81.5% |
| Other | 84.1% |
| **All (mAP50 96.6%, P 93.5%, R 93.3%)** | **82.6%** |

### Roles on our own broadcast clips

| | Before | **Final** |
|---|:---:|:---:|
| Batters with the correct striker / non-striker label, delivery shots of the 10 demos | 78% (frame by frame) | **100%** |
| Striker / non-striker label changes (10 demos) | 108 (frame by frame) | **0** |
| Striker, non-striker, bowler and umpire all correct, one delivery frame in each of 24 other clips | – | **24 / 24** |
| Frames with the umpire labelled, delivery shots of the 10 demos (867 frames) | 627 (round 1 detector) | **694** |

### Delivery outcome: 295 clips, 5-fold CV split by match

| Model | CV accuracy | CV macro-F1 | Leg-bye recall | Test accuracy |
|---|:---:|:---:|:---:|:---:|
| Clip length only (shortcut check) | 33.6% | – | – | – |
| Scene only | 71.5% | 0.686 | 35% | 73.6% |
| Scene + pose (v1) | 74.6% | 0.712 | 35% | 78.2% |
| **Scene + pose + gated close-ups (final)** | **76.6%** | **0.748** | **55%** | **80.5%** |

| Class | Six | Four | Normal | Wide | Leg bye |
|---|:---:|:---:|:---:|:---:|:---:|
| CV recall | 🟢 97.8% | 🟢 83.9% | 🟢 74.2% | 🟡 69.6% | 🟠 54.8% |
| CV precision | 78.9% | 78.3% | 76.7% | **88.9%** | 50.0% |

On the four requested classes alone (wide, leg bye, four, six), the model gets **73.7%** exact on the test set and **77.2%** with four and six merged as "boundary".

### 🔍 Honest notes

- **Leg byes are the hardest class.** We only have 31 clips, and the model finds 2 of the 7 in the test set. More data is the clearest next step.
- Detector scores are probably **optimistic**, because the public datasets contain near-duplicate frames across their splits.
- The 100% striker result comes from clips used to tune the rules. The **24/24 on other clips** is the fairer number, although one of them had led to a small rule fix earlier.
- Roles outside the delivery shot (replays, close-ups, crowd) are often wrong.
- Demo videos: **7 of 10** correct.

Full analysis, ablations, seed studies and failure cases: **[REPORT.md](REPORT.md)** · **[📄 PDF version](docs/Cricket_Activity_Tagger_Report.pdf)**.

---

## 🚀 Quick start

```bash
pip install -r requirements.txt          # also needs ffmpeg on PATH

python -m src.pipeline.run --video path/to/clip.mp4 \
  --detector weights/detector.pt \
  --activity weights/activity_classifier.pt \
  --out outputs/demo
```

**Outputs**
- `<name>_annotated.mp4`: boxes, roles, track IDs, confidences, outcome panel and event banner
- `<name>_frames.csv`: one row per detection per frame (frame, time, track ID, role + confidence, detector class + confidence, box, outcome, event)
- `<name>.json`: per-frame detections and outcome probabilities, window predictions, events and camera cuts

Clips up to 12 s are classified as one delivery. Longer videos use a 6 s sliding window with a 1 s stride.

### Weights

| File | What it is |
|---|---|
| `weights/detector.pt` | Round 2 detector (5 classes). It draws the boxes and roles |
| `weights/detector_round1.pt` | Round 1 detector. The outcome model takes its close-ups from this one |
| `weights/activity_classifier.pt` | Gated close-up outcome classifier (3-model ensemble) |

---

## 🛠️ Reproduce everything

<details>
<summary><b>1 · Build the clip dataset</b></summary>

**Automatic (recommended):** `scripts/auto_clips.py` searches YouTube using `configs/auto_sources.yaml`, splits each
video into deliveries by finding shot cuts and the end-on pitch camera, labels each one from the source or from the commentary
captions, and writes `data/clips_auto.csv` plus contact sheets in `data/review/`.
```bash
python scripts/auto_clips.py --config configs/auto_sources.yaml --out data
# review data/review/*.jpg and set label=drop on wrong rows in data/clips_auto.csv
python scripts/prepare_clips.py --csv data/clips_auto.csv --out data --frames --fps 5
```
**Extra wides and normal balls from Kaggle**
([dataset](https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls), CC0). Mirrored copies are skipped:
```bash
python scripts/folder_to_csv.py --root <unzipped_dataset> --map legalballs=normal wideballs=wide lbw=drop noballs=drop --prefix kgw --append-to data/clips_auto.csv
```
**Manual:** add rows to `data/clips.csv` (`clip_id,source_url,match_id,start_time,end_time,label,notes`) and run
`prepare_clips.py`. It cuts the clips, writes `data/manifest.csv` and builds match-level folds in `data/splits.csv`.
Raw footage is not redistributed. Only source URLs and timestamps are committed.
</details>

<details>
<summary><b>2 · Train the detector (Kaggle: notebooks 01 and 04)</b></summary>

Downloads the public Roboflow Universe datasets, remaps their classes (`configs/label_map.yaml`), merges them
(`scripts/merge_yolo_datasets.py`) and fine-tunes YOLO11m. Round 1 (`01_train_detector.ipynb`) has 4 classes. Round 2
(`04_train_detector_bowler.ipynb`) continues from round 1, adds the bowler as its own class, and adds signalling-umpire images.
Needs a `ROBOFLOW_API_KEY` Kaggle secret.
</details>

<details>
<summary><b>3 · Train the outcome classifier (Kaggle: notebook 02)</b></summary>

```bash
python scripts/extract_activity_features.py --data data --crop-detector weights/detector_round1.pt --features-dir features_crops --t 24 --views 6
python scripts/train_activity.py --data data --features-dir features_crops --model gated --ensemble 3 --out outputs
```
</details>

<details>
<summary><b>4 · Rebuild the report tables</b></summary>

```bash
python scripts/make_report_tables.py --data data --metrics outputs/metrics
python scripts/pose_signal_stats.py --data data --out outputs/metrics/pose_signal_stats.md
```
</details>

---

## 📁 Repository layout

```
configs/      class lists, label remapping, tracker and clip-source settings
scripts/      data collection, dataset merging, feature extraction, training, evaluation
src/detect/   tracker, camera-cut detector, role solvers
src/activity/ feature encoders (scene, pose, close-ups) and temporal models
src/pipeline/ end-to-end inference and overlay rendering
notebooks/    Kaggle training and demo notebooks (01–04)
weights/      trained detector and outcome-classifier weights
outputs/      demo videos + CSV/JSON, metrics, confusion matrices, training curves
data/         clip lists with labels, sources, timestamps and splits (no raw video)
```

## 📚 Data and licences

Detector: Roboflow Universe datasets, all **CC BY 4.0** (listed in [REPORT.md §5.1](REPORT.md)). Wides and normal balls:
Kaggle, **CC0**. Delivery clips: publicly available broadcast highlights, referenced by URL and timestamp only. They are used
for non-commercial evaluation and are not redistributed.

## 🙏 Acknowledgements

[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (detector and pose, AGPL-3.0) ·
[ByteTrack](https://github.com/ifzhang/ByteTrack) (tracking, through Ultralytics) ·
[DINOv2](https://github.com/facebookresearch/dinov2) (Meta, Apache-2.0) ·
[yt-dlp](https://github.com/yt-dlp/yt-dlp) and [FFmpeg](https://ffmpeg.org) (clip collection and video I/O) ·
Roboflow Universe dataset authors (see [REPORT.md §5.1](REPORT.md)).
