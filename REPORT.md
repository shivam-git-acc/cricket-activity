# Technical Report: Cricket Activity Tagger

**Shivam Patel** · Roll number 2025202030

## 1. Problem
Given broadcast cricket footage, the system must:
1. classify the outcome of a delivery (**wide, leg bye, boundary four/six**, plus a
   **normal** class for every other delivery),
2. detect every person on the field, assign a role (**striker, non-striker, bowler,
   umpire, wicketkeeper, other**), keep identities consistent across frames, and report confidences.
   The bowler is an extra role we added. In the assignment's list of roles it belongs to "Other Person".
3. render the result as overlaid MP4 video plus per-frame CSV/JSON.

## 2. System overview
```
video ─┬─► [pass 1] frame sampler ─► DINOv2 scene embedding + pose signal ──────────┐
       │              └► our detector ─► umpire & striker close-ups ─► DINOv2 ─► gate ┴► temporal classifier ─► outcome + event
       └─► [pass 2] YOLO11 (5 classes) ─► ByteTrack (reset at cuts) ─► one role per shot ─► roles + IDs + conf
                                                                              └──────► overlay renderer ─► MP4 / CSV / JSON
```

## 3. Player detection, tracking and roles
**Detector.** YOLO11m, initialised from COCO and fine-tuned on five classes:
`batter, wicketkeeper, umpire, bowler, other`. It was trained in two rounds. Round 1 had four classes, with the bowler
counted as `other`, and it often lost the umpire during a signal. Round 2 continued from round 1, with the bowler as its
own class and extra images of signalling umpires. We did not train striker and non-striker as
separate detector classes on purpose. A batter looks the same whichever end they are
at. The difference is *where* they stand, which is a geometric fact and not an
appearance one. Two of the public datasets do label the two batters separately, but we merged
both labels into `batter`. The striker rule is checked by eye on our own clips (see the role assignment below).

**Tracking.** ByteTrack (`configs/bytetrack_cricket.yaml`) with a 60-frame track buffer.
Fielders stand still for long periods and get briefly hidden behind each other, so
tracks need to stay alive through short gaps.

**Camera cuts (`src/detect/shots.py`).** A cut is flagged when the colour layout (three-part
hue-saturation histogram) and the pixels both change sharply. Tracks and roles are then reset,
so an ID can't carry over to a different person in the next shot. Track IDs are never reused
within a video.

**Role assignment (`src/detect/shot_roles.py`).** The video is read completely before it is drawn, so each
player's role is decided **once per camera shot**, from all the frames in that shot:
1. *Class*: each track gets the detector class with the most confidence-weighted votes in the shot. A track is
   split only if its box jumps and its class changes too, because then it has moved to another player.
2. *Field constraints*: at most 2 batters, 1 wicketkeeper, 1 bowler and 2 umpires on screen together. If too many
   players want the same class, we pick the combination that keeps the most votes. If a wide view shows only one batter, the next
   most batter-like player, preferably at the opposite end, is the second one.
3. *Striker / non-striker split*: in the usual end-on view (camera behind the bowler) the striker is at the far
   end, and being close to the wicketkeeper adds evidence. The main umpire always stands at the bowler's end, so
   when the umpire is beyond both batters, the camera is behind the striker and the rule is reversed. If no
   umpire is visible, the bowler is used the same way. Early frames count more, because the batters may run and cross
   after the ball is hit. A "keeper" at the non-striker's end is relabelled as the umpire, since the keeper stands
   behind the striker.
4. *Role confidence* = detector confidence × √(class-vote share) × end-assignment certainty.

The first version decided frame by frame (`src/detect/roles.py`, still used as a first guess for live use), and its
labels flickered. In the delivery shots of the 10 demo clips, we marked by eye which track is which player:

| | round 1 detector, frame by frame | round 1, per shot | round 2, per shot |
|---|---|---|---|
| batter boxes with the right striker / non-striker label | 78% | 100% | 100% |
| umpire and bowler boxes with the right label | not measured | not measured | 100% |
| frames where an umpire is labelled (867 frames) | not measured | 72% | 80% |
| striker / non-striker label changes, whole clips | 108 | 0 | 0 |

These clips were also used to develop the rules, so 100% is optimistic. It covers the players that were detected, not
the ones that were missed. On 24 other clips, from 24 different matches, we checked one delivery frame each: striker,
non-striker, umpire and bowler were right in all 24. An earlier version of the rules had been corrected on one of
these clips. Zero label changes follows largely from the design. Replays, side-on views and close-ups still get wrong
roles, for example a fielder labelled as a batter.

## 4. Delivery outcome classification
**Classes**: normal, wide, legbye, four, six. A *normal* class is essential: without
it, every delivery would be forced into one of the three target outcomes.

**Features (per frame, 24 frames per clip)**
- *Appearance*: frozen DINOv2-small, using the CLS token and mean patch token
  (768-d). This captures scene context such as boundary-rope shots, crowd shots,
  batters running, close-ups of the umpire, and the ball hitting the pad.
- *Umpire signal* (10-d): YOLO11-pose keypoints of the person with the strongest arm
  gesture in the frame. The features are wrist height relative to the shoulders,
  horizontal arm reach, arm elevation angle, knee raise, hand-to-knee distance, and
  two binary pose flags (arms straight out = wide, both arms up = six). These encode
  the signals defined in the Laws of Cricket, which are the most reliable cue for
  wides and leg byes.

- *Umpire and striker close-ups* (2 × 768-d): our own detector finds the umpire and the striker, and we
  embed a full-resolution crop of each with DINOv2. In a wide shot both are a few dozen pixels tall, so the
  whole-frame embedding can't show a hand signal. No pose rules are used: the model learns from pixels.
  If the umpire is lost for a few frames, which often happens while they signal, the box is borrowed
  from a nearby frame of the same shot. The close-ups come from the round 1 detector, because the model was trained
  with it. Using round 2 for them made no difference (see 6.3).

**Gated fusion (our design, `GatedCloseupClassifier`)**: each close-up is squeezed to 48 dims, and a
learned gate decides per frame how much of it to add to the scene features. During training a close-up is
hidden 20% of the time, so the model also works without it. The outputs of three models trained
with different random seeds are averaged.

**Temporal model**: LayerNorm → linear projection (256) + learned positional embedding →
2 residual 1D-conv blocks → BiGRU → attention pooling → linear classifier .
The attention weights also show *when* the decisive moment happened.

**Training**: AdamW (lr 1e-3, wd 1e-2, one-cycle schedule), 60 epochs, class-weighted
cross-entropy with label smoothing 0.1. Augmentation: 6 pre-extracted views per clip
(random temporal crop of 0–12 % at each end plus jittered frame positions) and
Gaussian feature noise. Clips longer than 5 s get 2 more views cut to a 1.8–3.5 s window, so that
clip length can't be used as a shortcut.

**Inference on long videos**: a 6 s sliding window with a 1 s stride. Each frame's
probabilities are averaged over the windows that cover it. Consecutive frames whose
top class is a non-normal outcome with ≥ 0.5 confidence become an *event* segment,
which is highlighted in the video. The classifier gives one answer per window, so the
banner starts 0.5 s before the frame with the highest temporal attention. This is an estimate of the
moment, because the model was never trained on event times. Clips of 12 s or less are treated as a single delivery.

## 5. Data
### 5.1 Sources
| Data | Used for | Source | Licence |
|---|---|---|---|
| Cricket player detection sets | detector | Roboflow Universe: `cricket-jjknd/cricket-oftm6` (2297 imgs), `adrian-charan/cricket-player-detection-vpvg4` (947), `university-vzscu/bowling-speed-r3pce` (574), `richa/cricket_player_detection-uvr6z` (279), `admin-xy1st/cricket_players_detection` (199) | CC BY 4.0 (all five) |
| Extra detector images (round 2, training only) | detector | Roboflow Universe: `neel-ckwq4/cricket-players-mugu4` (2604 imgs), `dil-project/umpire-wide` (2497); part of each was used | CC BY 4.0 (both) |
| Wide / legal-ball clips | outcome classifier | Kaggle: `shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls` (wide, legal→normal; LBW and no-ball dropped; mirrored duplicates removed) | CC0: Public Domain |
| Delivery clips | outcome classifier | publicly available broadcast highlights on YouTube; URLs and timestamps in `data/clips_auto.csv` | used for non-commercial evaluation only. Raw video is not redistributed |
| Pretrained weights | backbone | COCO YOLO11m / YOLO11s-pose (Ultralytics, AGPL-3.0), DINOv2-small (Meta, Apache-2.0) | as stated |

### 5.2 Annotation methodology
- **Clips**: built semi-automatically by `scripts/auto_clips.py`. It cuts videos into deliveries
  and proposes a label from the video type or the commentary captions. The proposals were then
  checked against contact sheets and the change in the on-screen score, and wrong or unclear
  clips were corrected or dropped. A few leg byes are confirmed by commentary only. The Kaggle
  clips keep their original folder labels and were not re-checked.
- **Detector labels**: public datasets were remapped to our 5 classes
  (`configs/label_map.yaml`). Ball, bat and stumps classes were dropped, and polygons
  were converted to boxes. The two extra sets leave some visible people unlabelled. The round 1 detector was used to
  label the clear batters, keepers and umpires among them, and any other person it found was painted grey
  (examples: `outputs/detector_training_v2/added_images.jpg`). Images that look the same as a validation or test image
  were left out. No frames from our own clips were added to the detector training set.

### 5.3 Splits
Clips are assigned to 5 folds **by match** (`scripts/prepare_clips.py`). A greedy
assignment balances the label counts across folds, so no match appears in both
training and test. Fold 0 is the held-out **test** set, fold 1 is **validation**,
and folds 2–4 are **training**. Detector datasets keep their original
train/valid/test splits.

| class | train | val | test | total | YouTube | Kaggle |
|---|---|---|---|---|---|---|
| normal | 48 | 15 | 30 | 93 | 52 | 41 |
| wide | 34 | 10 | 25 | 69 | 39 | 30 |
| leg bye | 20 | 4 | 7 | 31 | 31 | 0 |
| four | 33 | 11 | 12 | 56 | 56 | 0 |
| six | 21 | 12 | 13 | 46 | 46 | 0 |
| **total** | 156 | 52 | 87 | **295** | 224 | 71 |

Some clips, including three whole matches, are reserved for testing and are never trained on in any
fold (35 test clips in total). Detector images: 3,911 train in round 1 and 6,987 in round 2,
627 validation, 424 test.

## 6. Results
All tables can be rebuilt with `python scripts/make_report_tables.py`.

### 6.1 Detector (424 held-out test images)
Both rounds are scored with the same code on the same test images. For the comparison, the round 2 bowler counts as
`other`, as in round 1.

| mAP50-95 | round 1 | round 2 | round 2, all 5 classes (final) |
|---|---|---|---|
| batter | 82.4% | 82.7% | 82.7% |
| wicketkeeper | 78.3% | 78.2% | 78.2% |
| umpire | 86.7% | 86.5% | 86.5% |
| bowler | – | – | 81.5% |
| other | 82.0% | 82.0% | 84.1% |
| **all** | **82.3%** | **82.4%** | **82.6%** |

Final model: mAP50 96.6%, precision 93.5%, recall 93.3%. Round 2 is no better on the old classes. What it adds:

| | round 1 | round 2 |
|---|---|---|
| signalling umpires found (143 images, confidence 0.25) | 29% | 99% |
| frames with an umpire labelled, delivery shots of the 10 demo clips | 627 of 867 | 694 of 867 |
| the same, in m0037, where the umpire signals wide | 193 of 250 | 250 of 250 |

The demo counts include the role rules, which also changed between the rounds. They went down slightly in two clips
(a0074 from 32 to 26 frames, a0005 from 33 to 31).

**These scores are optimistic.** The public datasets contain many near-identical frames from the same
videos and keep their original splits, so similar frames may be in both training and test. This is also true for the
143 signal images, which come from the same dataset as the added umpire images. On our
broadcast clips the detector is clearly weaker (see 6.4).

Round 1 trained for 60 epochs and round 2 for 30. Curves: `outputs/detector_training/` and
`outputs/detector_training_v2/`. Comparison: `outputs/metrics/round2_detector_comparison.json`. Ultralytics' own
scoring gave round 1 83.2% (mAP50 97.6%). Our scoring code gives slightly lower numbers, so only compare numbers
within the table.

### 6.2 Outcome classifier (final model)
| set | accuracy | macro-F1 |
|---|---|---|
| 5-fold cross-validation by match (295 clips) | 76.6% | 0.748 |
| held-out test (87 clips) | 80.5% | 0.739 |
| the 35 test clips never used for training in any fold | 68.6% | – |
| clip length only (sanity check, CV) | 33.6% | – |

CV accuracy per fold ranges from 69% to 81%.

| class | CV precision | CV recall | test precision | test recall | test clips |
|---|---|---|---|---|---|
| normal | 76.7% | 74.2% | 77.8% | 93.3% | 30 |
| wide | 88.9% | 69.6% | 100.0% | 68.0% | 25 |
| leg bye | 50.0% | 54.8% | 40.0% | 28.6% | 7 |
| four | 78.3% | 83.9% | 73.3% | 91.7% | 12 |
| six | 78.9% | 97.8% | 85.7% | 92.3% | 13 |

**Only the requested classes** (wide, leg bye, four, six). A clip that is called normal counts as wrong:

| set | clips | exact class | with four/six merged as boundary | normal kept as normal |
|---|---|---|---|---|
| CV | 202 | 77.7% | 80.7% | 74.2% |
| test | 57 | 73.7% | 77.2% | 93.3% |

Confusion matrices: `outputs/metrics/activity_cv_confusion.png`, `activity_test_confusion.png`.

**Why the pose signal alone was not enough.** We measured how often each pose flag appears in the 16 sampled
frames, by class (`scripts/pose_signal_stats.py`, share of clips):

| class | wide pose | both arms up | hand near raised knee |
|---|---|---|---|
| normal | 0.03 | 0.28 | 0.12 |
| wide | 0.13 | 0.10 | 0.09 |
| leg bye | 0.00 | 0.03 | 0.16 |
| four | 0.02 | 0.14 | 0.20 |
| six | 0.02 | 0.35 | 0.26 |

The knee tap is as common in fours and sixes as in leg byes. The person with the strongest arm gesture is
often not the umpire, the umpire is small in wide shots, and 16 frames can miss a short signal.

### 6.3 Umpire and striker close-ups
The first version (v1) used only the scene and the pose signal, and found 35% of leg byes in cross-validation.
We then added the close-ups. All versions use the same folds.

| model | CV accuracy | CV macro-F1 | CV leg-bye recall | test accuracy | test macro-F1 |
|---|---|---|---|---|---|
| scene only, 16 frames | 71.5% | 0.686 | 35.5% | 73.6% | 0.661 |
| scene + pose, 16 frames (v1) | 74.6% | 0.712 | 35.5% | 78.2% | 0.705 |
| scene only, 24 frames | 74.2% | 0.710 | 35.5% | 79.3% | 0.732 |
| scene + pose, 24 frames | 75.6% | 0.734 | 48.4% | 79.3% | 0.750 |
| scene + close-ups concatenated, no pose | 70.2% | 0.680 | 41.9% | 75.9% | 0.699 |
| scene + pose + close-ups concatenated | 73.9% | 0.720 | 51.6% | 78.2% | 0.706 |
| **scene + pose + gated close-ups, 3 models (final)** | **76.6%** | **0.748** | **54.8%** | **80.5%** | 0.739 |

All rows except the last are a single training run, and one run can move macro-F1 by 0.02 or more. So we
repeated the main comparison over several random seeds (CV, mean of single models):

| model | macro-F1, seeds 1–3 | macro-F1, 6 new seeds | leg-bye recall, 6 new seeds |
|---|---|---|---|
| scene + pose, 16 frames (v1) | 0.711 ± 0.009 | 0.695 ± 0.012 | 0.34 |
| scene + pose, 24 frames | 0.713 ± 0.022 | not repeated | – |
| gated close-ups | 0.732 ± 0.004 | 0.719 ± 0.011 | 0.45 |

**Reading the result.** The gated close-ups give a small but repeatable gain, mostly in leg byes. Part of the
final model's gain comes from averaging three models. Averaging three v1 models gives 0.720, 0.702 and 0.677 in
three trials, against 0.748, 0.722 and 0.730 for the gated model.

**Close-ups from the round 2 detector.** We also remade all close-ups with the better detector and retrained with six
random seeds on the same folds. The result is a tie:

| close-ups from | CV macro-F1, mean of 6 single models | 6 models averaged: CV accuracy | macro-F1 | leg-bye recall |
|---|---|---|---|---|
| round 1 (used) | 0.725 | 76.3% | 0.743 | 0.52 |
| round 2 | 0.726 | 76.6% | 0.745 | 0.52 |

With the final recipe (3 models), round 2 close-ups gave a CV macro-F1 of 0.736 and 79.3% on the test clips, against
0.748 and 80.5%. Because nothing improved, we kept the outcome model as it was. Finding the umpire more often is
therefore not enough. The number of clips is more likely the limit, especially for leg byes.

**What did not improve.** Test leg-bye recall stays at 2 of 7, and wides drop from 18 to 17 of 25. On the
35 test-only clips the final model gets 24 right, one fewer than v1. The design was chosen on cross-validation,
whose folds include the test clips, so these numbers may be slightly optimistic.

### 6.4 Demo videos
`outputs/demo/` has two test clips per class, chosen before looking at any prediction. The final model gets 7 of 10 right.

| clip | actual | predicted | confidence |
|---|---|---|---|
| a0005 | four | four | 92% |
| a0074 | four | four | 79% |
| a0011 | six | six | 89% |
| a0075 | six | six | 93% |
| m0050 | wide | wide | 71% |
| m0037 | wide | **leg bye** | 96% |
| m0009 | leg bye | leg bye | 49% |
| m0024 | leg bye | **normal** | 55% |
| a0072 | normal | normal | 62% |
| m0064 | normal | **leg bye** | 75% |

In m0037 the umpire clearly signals wide and the close-up shows it, but the model still says leg bye. A likely
reason is that this match, filmed from behind the striker, looks like other leg-bye clips in the data.

What still goes wrong in them: after the camera zooms out in m0024 the umpire is labelled "bowler", and later "other".
Outside the delivery shot, roles are often wrong: fielders or spectators labelled as umpire (m0009, a0075), a batter in
close-up labelled as keeper (a0075), and a fielder labelled as a batter (m0050, m0064). Distant fielders and big
close-ups often get no box, and at least one camera cut is missed.

## 7. Assumptions
- The footage is standard broadcast coverage, with the main delivery shot filmed end-on. Side-on views are not handled.
- Each input clip holds at most one delivery, or a long video is processed with a sliding window.
- The umpire's signal, or the boundary shot, appears inside the clip window.

## 8. Limitations
- **Small dataset** (tens of clips per class), so the metrics have wide confidence
  intervals. We report cross-validation for that reason.
- **Leg byes** are rare (31 clips, 7 in test) and visually subtle, so they are the weakest class.
  One test clip is worth 14 points of recall.
- **Source bias**: all Kaggle clips are about 2 s long and only normal or wide, while YouTube clips are
  about 10 s. Clip length alone reaches 33.6%, but other differences between the sources may still help the model.
- Some Kaggle training and test clips probably come from the same matches, because the dataset doesn't say.
- The classifier sees the whole frame, including the scoreboard, and may use it as a cue.
- **Event time** is estimated from attention, not learned.
- **Detector domain gap**: it was trained mostly on wide pitch views. Close-ups, replays and crowd shots are rare in its data.
- **Camera cuts**: IDs only stay consistent within a shot, and some cuts are missed.

## 9. Improvements and next steps
- Add frames from our own clips to the detector training set, mainly close-ups,
  replays and distant fielders.
- Collect more leg byes from more matches.
- Mask the scoreboard, to check how much the classifier relies on it.
- Ball detection and trajectory features (for example, the ball passing wide of the
  return crease).
- End-to-end fine-tuning of a video transformer (VideoMAE) once there are a few
  hundred clips per class.
- Pitch/crease keypoint detection, to replace the image-space geometry heuristic
  with real field coordinates.

## 10. Development log
1. **Dataset**: automatic delivery cutting and labelling, then score checks. One four/six label was corrected
   during review, and a search of commentary captions raised the number of leg byes to 31.
2. **Detector**: YOLO11m trained for 60 epochs on five merged public datasets.
3. **Classifier v1**: DINOv2 + pose signal, with an appearance-only ablation.
4. **First demo videos** showed the banner starting before the ball was bowled, duplicate boxes on one person,
   and striker/non-striker swapped when the camera is behind the striker. All three were addressed, and tracking
   now resets at camera cuts.
5. **Error analysis**: in one missed wide, the umpire clearly signals but the detector loses them at that moment.
   This led to the umpire and striker close-ups.
6. **Close-ups**: simply concatenating them gave no clear gain (too many inputs for about 200 training clips). Gated
   fusion did, and it became the final model.
7. **Roles per shot**: striker and non-striker labels still flickered in the demo videos, so roles are now decided once
   per camera shot.
8. **Detector round 2**: the bowler became its own class and signalling umpires were added to the training images. It
   replaced round 1 for boxes and roles, but made no difference to the outcome model.
9. **Class-score adjustment** (a bias per class, fitted with nested cross-validation) gave no gain: macro-F1 0.746
   against 0.748 without it. Not used.
