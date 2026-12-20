
# Benchmark Results

**Date:** December 20, 2026

## 1. Environment

| Component | Configuration |
|---|---|
| CPU | Intel Core i5-13420H |
| Operating system | Linux / CachyOS |
| Desktop compositor | Hyprland |
| Python | 3.12.16 |
| Environment manager | uv |
| Computer vision | NumPy / OpenCV |
| Image processing | Pillow |
| Game runtime | Wine |
| Recent gameplay resolution | 1840x1053 |
| Synthetic resolution | 384x384 |

## 2. Regression testing

| Checkpoint | Result |
|---|---:|
| Final test count | 4,821 |
| New synthetic generator tests | 105 |
| First dataset verification | 9.71 s |
| Final complete verification | 11.26 s |
| Reported failures | 0 |

All reported Ruff checks completed successfully
after automatic fixes.

The 105 new tests cover deterministic synthetic
generation, visibility and annotation geometry.

## 3. Spatial recovery experiment

| Observation | Attempt 03 | Attempt 04 | Attempt 06 |
|---|---:|---:|---:|
| Baseline birds | 3 | 2 | 2 |
| Baseline pigs | 1 | 1 | 1 |
| Loaded bird verified | Yes | Yes | No |
| Recoverable candidates | 0 | 0 | 1 |

Attempt 04:

- Spatial hypotheses: 36
- Comparisons: 9,666
- Search latency: 2,137.269 ms
- Accepted hypotheses: 0

Attempt 06:

- Spatial hypotheses: 36
- Comparisons: 9,666
- Search latency: 2,081.335 ms
- Accepted hypotheses: 9
- Recovered species: Red
- Appearance score: 0.762551
- Classification margin: 0.044850
- Coverage: 1.0000

The exhaustive search demonstrated recoverability
but was too expensive for unrestricted production use.

## 4. Autonomous gameplay

### Legacy perception session

| Metric | Result |
|---|---:|
| Levels started | 1 |
| Mastered levels | 0 |
| Attempts | 5 |
| Terminal attempts | 4 |
| Victories | 4 |
| Three-star victories | 0 |
| Shots executed | 4 |
| Session duration | 124.964 s |
| Seconds per shot | 31.241 |
| Median planning latency | 572.671 ms |
| P95 planning latency | 614.336 ms |

Termination reason:

Opening-scene validation mismatch.

### Refined perception session

| Metric | Result |
|---|---:|
| Levels started | 2 |
| Mastered levels | 1 |
| Attempts | 3 |
| Terminal attempts | 2 |
| Victories | 2 |
| Three-star victories | 1 |
| Shots executed | 2 |
| Session duration | 167.005 s |
| Seconds per shot | 83.502 |
| Median planning latency | 567.555 ms |
| P95 planning latency | 599.113 ms |

Termination reason:

Loaded-bird perception unresolved.

### Inventory continuation

A subsequent session confirmed an initial
five-bird inventory and executed one shot.

Post-shot launch verification and inventory
reconstruction remained uncertain.

No additional mastered level was confirmed.

## 5. Asset inventory

| Metric | Count |
|---|---:|
| Registered sprites | 99 |
| Ignored assets | 124 |
| Sprite-based classes | 10 |
| Missing sprite species | 0 |
| Gameplay PNG files | 1,625 |
| Evaluation PNG files | 371 |
| Combined PNG inventory | 1,996 |

Combined PNG inventory is a file count rather
than a count of unique or verified training images.

## 6. Automated background extraction

| Metric | Result |
|---|---:|
| Source gameplay frames | 10 |
| Sky backgrounds | 48 |
| Ground backgrounds | 48 |
| Total backgrounds | 96 |
| Manual background crops | 0 |

## 7. Synthetic dataset generation

| Metric | Pilot | Training V1 |
|---|---:|---:|
| Generated images | 1,000 | 10,000 |
| Background count | 96 | 96 |
| Image resolution | 384x384 | 384x384 |
| Generated negatives | 96 | 1,051 |
| Entity annotations | 4,983 | 49,112 |
| Occluded entities | 847 | 8,552 |
| Generation duration | 3.905 s | 43.607 s |
| Throughput | 256.07 img/s | 229.32 img/s |
| Mean bounding-box width | 35.27 px | 35.43 px |
| Mean bounding-box height | 34.03 px | 34.17 px |
| Mean visibility | 0.9611 | 0.9595 |
| Occlusion rate | 17.00% | 17.41% |

## 8. Synthetic class distribution

| Class | Pilot | Training V1 |
|---|---:|---:|
| Red | 487 | 4,925 |
| Yellow | 541 | 4,811 |
| Blue | 531 | 4,906 |
| Black | 492 | 4,877 |
| White | 495 | 4,910 |
| Green | 497 | 4,886 |
| Terence | 488 | 4,934 |
| Orange | 483 | 4,960 |
| Pink | 483 | 4,994 |
| Pig | 486 | 4,909 |
| Slingshot | 0 | 0 |
| Total | 4,983 | 49,112 |

Training V1 class balance:

- Largest class: 4,994 annotations.
- Smallest class: 4,811 annotations.
- Largest-to-smallest ratio: 1.038.

## 9. Dataset validation

| Metric | Pilot | Training V1 |
|---|---:|---:|
| Input images | 1,000 | 10,000 |
| Valid unique images | 977 | 9,139 |
| Duplicates removed | 23 | 861 |
| Duplicate removal rate | 2.30% | 8.61% |
| Conflicting annotations | 0 | 0 |
| Unique negative images | 73 | 190 |
| Retained annotations | 4,983 | 49,112 |
| Validation and export duration | 1.100 s | 10.074 s |
| Export status | PASS | PASS |

All generated positive annotations were retained
after exact duplicate removal.

The exported data remains training-only.

Held-out evaluation status: NOT READY.

## 10. Classical perception teacher

| Metric | Result |
|---|---:|
| Source recordings | 160 |
| Unique processed frames | 157 |
| Duplicate frames | 3 |
| Held-out frames skipped | 0 |
| Processed frames | 157 |
| Stable pseudo-labels | 586 |
| Uncertain predictions | 291 |
| Rejected candidates | 4,915 |
| Total processing duration | 145.875 s |
| Median processing latency | 801.817 ms |
| P95 processing latency | 1,464.319 ms |

Each processed frame includes two perception
observations.

These timings therefore represent the teacher
pipeline rather than a single runtime detection.

### Stable class coverage

| Class | Predictions |
|---|---:|
| Red | 219 |
| Pig | 210 |
| Slingshot | 157 |
| Total | 586 |

Stable slingshot predictions were obtained in
157 of 157 processed observations.

This is a consistency measurement, not
ground-truth detection accuracy.

## 11. Hard-example mining

| Metric | Result |
|---|---:|
| Source frames | 157 |
| Original candidate observations | 5,792 |
| Unique image patches | 977 |
| Duplicate patches | 4,726 |
| Skipped candidates | 89 |
| Processing duration | 2.865 s |
| Automatically assigned negative labels | 0 |

### Example pools

| Pool | Count |
|---|---:|
| Rejected candidates | 641 |
| Provisional positives | 244 |
| Uncertain candidates | 91 |
| Mixed evidence | 1 |
| Total | 977 |

### Provisional positive classes

| Class | Unique patches |
|---|---:|
| Pig | 93 |
| Red | 85 |
| Slingshot | 66 |
| Total | 244 |

### Dataset assignments

| Assignment | Count |
|---|---:|
| Training | 15 |
| Unassigned | 962 |
| Total | 977 |

Unassigned patches must not automatically enter
independent evaluation datasets.

## 12. Rejection distribution

| Reason | Observations |
|---|---:|
| Unsupported pig | 3,018 |
| Queue fragment | 541 |
| Pig scale | 460 |
| Queue species conflict | 308 |
| Loaded species conflict | 202 |
| Terrain conflict | 134 |
| Low score | 75 |
| Pig at anchor | 68 |
| Ambiguous | 19 |
| Loaded fragment | 1 |

These values describe reported rejection reasons
in the mined candidate observations.

They do not measure verified false negatives
or independently established recognition errors.

## 13. Performance summary

| Component | Result |
|---|---:|
| Final regression tests | 4,821 |
| Synthetic generation | 229.32 img/s |
| Unique training images | 9,139 |
| Synthetic training annotations | 49,112 |
| Synthetic occluded entities | 8,552 |
| Stable real-image pseudo-labels | 586 |
| Unique mined real-image patches | 977 |
| Conflicting synthetic annotations | 0 |

## 14. Outstanding benchmarks

The following measurements require a trained
learned detector and independent evaluation:

- Precision.
- Recall.
- Mean average precision.
- Per-class detection accuracy.
- Real-image generalization.
- Occluded entity detection accuracy.
- Learned perception latency.
- Hybrid perception latency.
- Temporal inventory reliability.
- Consecutive three-star level mastery.

No learned-model accuracy or deployment
performance is claimed at this checkpoint.
