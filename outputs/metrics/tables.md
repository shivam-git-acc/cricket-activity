### Clips per class and split

| class | train | val | test | total |
|---|---|---|---|---|
| normal | 48 | 15 | 30 | 93 |
| wide | 34 | 10 | 25 | 69 |
| legbye | 20 | 4 | 7 | 31 |
| four | 33 | 11 | 12 | 56 |
| six | 21 | 12 | 13 | 46 |
| total | 156 | 52 | 87 | 295 |

### detector_roles_v1 (test split)

| class | mAP50-95 |
|---|---|
| batter | 84.1% |
| wicketkeeper | 79.2% |
| umpire | 86.6% |
| other | 82.9% |
| **all** | 83.2% |

mAP50 97.6%, precision 95.0%, recall 95.1%

### detector_roles_v2 (test split)

| class | mAP50-95 |
|---|---|
| batter | 82.7% |
| wicketkeeper | 78.2% |
| umpire | 86.5% |
| other | 84.1% |
| bowler | 81.5% |
| **all** | 82.6% |

mAP50 96.6%, precision 93.5%, recall 93.3%

### Outcome classifier

| model | CV accuracy | CV macro-F1 | test accuracy | test macro-F1 |
|---|---|---|---|---|
| scene + pose + gated close-ups, 24 frames, 3 models (final) | 76.6% | 0.748 | 80.5% | 0.739 |
| scene + pose + close-ups concatenated, 24 frames | 73.9% | 0.720 | 78.2% | 0.706 |
| scene + close-ups concatenated, no pose, 24 frames | 70.2% | 0.680 | 75.9% | 0.699 |
| scene + pose, 24 frames | 75.6% | 0.734 | 79.3% | 0.750 |
| scene only, 24 frames | 74.2% | 0.710 | 79.3% | 0.732 |
| scene + pose, 16 frames (v1) | 74.6% | 0.712 | 78.2% | 0.705 |
| scene only, 16 frames (v1) | 71.5% | 0.686 | 73.6% | 0.661 |
| clip length only (baseline) | 33.6% | – | – | – |

Clips reserved for testing only: 68.6% of 35.

### Cross-validation: per class

| class | precision | recall | F1 | clips |
|---|---|---|---|---|
| normal | 76.7% | 74.2% | 0.75 | 93 |
| wide | 88.9% | 69.6% | 0.78 | 69 |
| legbye | 50.0% | 54.8% | 0.52 | 31 |
| four | 78.3% | 83.9% | 0.81 | 56 |
| six | 78.9% | 97.8% | 0.87 | 46 |

### Test: per class

| class | precision | recall | F1 | clips |
|---|---|---|---|---|
| normal | 77.8% | 93.3% | 0.85 | 30 |
| wide | 100.0% | 68.0% | 0.81 | 25 |
| legbye | 40.0% | 28.6% | 0.33 | 7 |
| four | 73.3% | 91.7% | 0.81 | 12 |
| six | 85.7% | 92.3% | 0.89 | 13 |

### Requested classes only (wide, leg bye, four, six)

| set | clips | exact class | with four/six merged | flagged as some event | normal kept as normal |
|---|---|---|---|---|---|
| CV | 202 | 77.7% | 80.7% | 89.6% | 74.2% |
| test | 57 | 73.7% | 77.2% | 86.0% | 93.3% |

A requested-class clip that is called normal counts as wrong here.
