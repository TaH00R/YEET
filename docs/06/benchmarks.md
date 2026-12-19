
# Benchmark Results

**Date:** December 19, 2026

## 1. Environment

| Component | Configuration |
|---|---|
| CPU | Intel Core i5-13420H |
| Operating system | Linux / CachyOS |
| Desktop compositor | Hyprland |
| Python | 3.12.16 |
| Environment manager | uv |
| Computer vision | NumPy / OpenCV |
| Game runtime | Wine |
| Latest capture resolution | 1920x1080 |

Earlier experiments used different capture resolutions.
Timing comparisons are restricted to their reported workloads.

## 2. Test suite progression

| Checkpoint | Passing tests |
|---|---:|
| Initial verification | 4073 |
| Universal bird recognition | 4090 |
| Appearance optimization | 4249 |
| Contextual perception | 4347 |
| Production perception | 4385 |
| Gameplay lifecycle | 4412 |
| Pig search regions | 4466 |
| Multiview perception | 4544 |
| Shared template evaluation | 4590 |
| Score recognition recovery | 4679 |

Increase between the first and last confirmed full-suite runs:
606 passing tests.

The five newest loaded-recovery test functions were checked
separately with mocked recognition results.

A final complete test-suite count remains unconfirmed.

## 3. Appearance classifier

| Dataset | Samples | Accuracy | Accepted accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Clean | 200 | 99.50% | 100% | 0.9974 |
| Lighting | 200 | 98.50% | 100% | 0.9919 |
| Noise | 200 | 100% | 100% | 1.0000 |
| Localization error | 200 | 100% | 100% | 1.0000 |
| Combined | 200 | 95.50% | 100% | 0.9765 |

Overall samples: 1000
Correct classifications: 987
Rejected observations: 13
Misclassifications: 0

These are controlled recognition experiments, not full-level
gameplay accuracy measurements.

## 4. Appearance optimization

### Clean observations

| Configuration | Accuracy | Median | Speedup |
|---|---:|---:|---:|
| Reference | 100% | 146.2294 ms | 1.00x |
| 2 species x 1 template | 100% | 5.7573 ms | 25.40x |
| 3 species x 1 template | 100% | 8.2881 ms | 17.64x |
| 4 species x 2 templates | 100% | 20.8832 ms | 7.00x |
| 6 species x 2 templates | 100% | 32.6180 ms | 4.48x |

### Combined disturbances

| Configuration | Accuracy | Median | Speedup |
|---|---:|---:|---:|
| Reference | 99% | 167.0010 ms | 1.00x |
| 2 species x 1 template | 97% | 6.1686 ms | 27.07x |
| 3 species x 1 template | 97% | 9.1688 ms | 18.21x |
| 4 species x 2 templates | 99% | 22.5489 ms | 7.41x |
| 6 species x 2 templates | 99% | 35.3296 ms | 4.73x |

Descriptor memory: 16.24 KiB.

The blue-to-Terence confusion remained present in the
combined-disturbance experiment.

## 5. Bird inventory bookkeeping

### Duplicate-event handling

| Metric | Result |
|---|---:|
| Duplicate events | 100000 |
| Duplicate events applied | 0 |
| Duplicate events rejected | 100000 |
| Median replay latency | 1.1020 us |
| Equivalent median throughput | 907441 events/s |

### Randomized level simulation

| Metric | Result |
|---|---:|
| Simulated levels | 1000 |
| Initial birds | 5545 |
| Completed shots | 5545 |
| Duplicate events | 28175 |
| Missed flight detections | 1601 |
| Inventory invariant violations | 0 |
| Median shot bookkeeping | 21.1800 us |

### Detector noise

False-positive rate was fixed at 10%.

| Detection dropout | Raw count MAE | Inventory MAE |
|---|---:|---:|
| 0% | 0.092 | 0.000 |
| 10% | 0.322 | 0.000 |
| 30% | 0.831 | 0.000 |
| 50% | 1.361 | 0.000 |
| 70% | 1.947 | 0.000 |
| 90% | 2.511 | 0.000 |

This simulation assumes reliable bookkeeping events.
It does not establish zero inventory error during live
initialization or uncertain launch observations.

## 6. Production perception

| Scene | Legacy median | Refined median | Speedup |
|---|---:|---:|---:|
| First frame | 443.469 ms | 46.520 ms | 9.53x |
| Prepared scene | 386.482 ms | 45.390 ms | 8.51x |
| Playing | 393.743 ms | 44.837 ms | 8.78x |
| Shadow failure | 327.028 ms | 41.301 ms | 7.92x |

Production scene regressions: 4/4.

These earlier warm-path results do not represent the latency
of all later live scenes.

Later gameplay profiling identified expensive terrain
reconstruction and pig recovery paths.

## 7. Camera registration

| Observation | Scale | Median error | Latency |
|---|---:|---:|---:|
| Zoomed | 1.444736 | 0.2033 px | 240.249 ms |
| Panned | 1.444781 | 0.2092 px | 169.290 ms |
| Reverse-panned | 1.444692 | 0.2108 px | 162.599 ms |
| Restored | 1.000000 | 0.0000 px | 163.184 ms |

The final recorded restoration recovered the identity
transformation.

## 8. Multiview pig detection

| Observation | Verified pigs |
|---|---:|
| Restored overview | 2 |
| Zoomed | 2 |
| Panned | 2 |

Minimum reported best projected IoU: 0.8403.

Initial unbounded small-template searches produced
20-28 verified detections due to grass false positives.

Scale-aware searches reduced the diagnostic detections to
the two genuine pigs.

## 9. Shared sprite response optimization

| Observation | Reference sprite median | Shared median | Speedup |
|---|---:|---:|---:|
| Restored | 6027.206 ms | 2913.500 ms | 2.07x |
| Zoomed | 4049.609 ms | 2280.210 ms | 1.78x |
| Panned | 4227.059 ms | 2439.819 ms | 1.73x |

### Response evaluations

| Observation | Reference | Shared | Reduction |
|---|---:|---:|---:|
| Restored | 13608 | 1512 | 88.89% |
| Zoomed | 9072 | 1944 | 78.57% |
| Panned | 9396 | 2268 | 75.86% |

Bounding-box equivalence: 1.0000 minimum matched IoU.

Regressions passed: 3/3.

The reduction in response evaluation count is larger than
the wall-clock speedup because individual evaluations
process different response-map sizes.

## 10. Score recognition

| Attempt | Expected score | Recognized score | Confidence | Latency |
|---|---:|---:|---:|---:|
| 001 | 32020 | 32020 | 0.8294 | 10.0579 ms |
| 002 | 32020 | 32020 | 0.8294 | 5.8466 ms |
| 003 | 40540 | 40540 | 0.9533 | 42.8595 ms |
| 004 | 40460 | 40460 | 0.8516 | 5.8237 ms |

Calibration replay: 4/4 correct.
Median recognition latency: 7.9522 ms.

Some replay samples contributed calibration templates.
The measured accuracy is therefore not held-out accuracy.

## 11. Autonomous campaign

### Before mastery

Campaign:
data/gameplay/phase67_campaign_20261219_091809/

| Metric | Result |
|---|---:|
| Attempts | 5 |
| Terminal attempts | 4 |
| Victories | 4 |
| Three-star victories | 0 |
| Shots executed | 7 |
| Elapsed | 389.558 s |
| Seconds per shot | 55.651 s |
| Planning median | 113.867 ms |

### First mastered level

Campaign:
data/gameplay/phase67_mastery_20261219_093734/

| Metric | Result |
|---|---:|
| Levels started | 2 |
| Levels mastered | 1 |
| Attempts | 3 |
| Terminal attempts | 2 |
| Victories | 2 |
| Three-star victories | 1 |
| Shots executed | 2 |
| Elapsed | 129.905 s |
| Seconds per shot | 64.952 s |
| Worker median | 43.877 s |
| Planning median | 114.579 ms |
| Planning P95 | 115.874 ms |

First successful autonomous three-star mastery and
automatic progression were demonstrated.

The next level stopped during perception preparation.

## 12. Occluded loaded-bird recognition

Dataset:
data/gameplay/phase67_continuation_20261219_094251/
level_001/attempt_001/shot_001/preparation/

Ten recorded preparation frames from the next physical level.

Ground truth per frame:
Three birds, including one loaded Red, and one pig.

| Frame | Before birds | After birds | Loaded recovered | Regression |
|---|---:|---:|---|---|
| 01 | 2 | 3 | Yes | Pass |
| 02 | 2 | 3 | Yes | Pass |
| 03 | 2 | 3 | Yes | Pass |
| 04 | 1 | 2 | Yes | Fail |
| 05 | 2 | 3 | Yes | Pass |
| 06 | 2 | 2 | No | Fail |
| 07 | 2 | 3 | Yes | Pass |
| 08 | 2 | 3 | Yes | Pass |
| 09 | 2 | 3 | Yes | Pass |
| 10 | 2 | 3 | Yes | Pass |

### Recognition accuracy

| Metric | Before | After |
|---|---:|---:|
| Loaded-bird recovery | 0/10 | 9/10 |
| Complete scene accuracy | 0/10 | 8/10 |
| Correct pig count | 10/10 | 10/10 |

The observations are temporally correlated frames from one
scene. They are not independent levels.

### Verification latency

| Frame | Cold latency | Warm median |
|---|---:|---:|
| 01 | 65.597 ms | 1.238 ms |
| 02 | 66.245 ms | 1.241 ms |
| 03 | 67.323 ms | 1.229 ms |
| 04 | 68.270 ms | 1.268 ms |
| 05 | 66.841 ms | 1.207 ms |
| 06 | 65.246 ms | 1.208 ms |
| 07 | 65.251 ms | 1.203 ms |
| 08 | 65.802 ms | 1.197 ms |
| 09 | 66.052 ms | 1.237 ms |
| 10 | 65.614 ms | 1.193 ms |

Reported cold median: 65.927 ms.
Reported warm median: 1.219 ms.

Cold-to-warm speedup: 54.08x.
Verification latency reduction: approximately 98.15%.

Each frame produced:

- 10 recovery cache hits
- 1 recovery cache miss
- 1 cached entry
- 0 evictions

Total recovery cache hits: 100.
Total recovery cache misses: 10.
Cache hit rate: 90.91%.

This benchmark intentionally repeats unchanged observations.
Live cache hit rates will depend on animation and camera motion.

## 13. Reproduction

### Lint and formatting

    uv run ruff check src tests scripts benchmarks
    uv run ruff format --check src tests scripts benchmarks

### Full test suite

    uv run pytest -q

### Inventory benchmarks

    uv run python benchmarks/bird_inventory_experiment.py

### Score calibration replay

    uv run python scripts/calibrate_campaign_scores.py

### Inspection perception

    uv run python benchmarks/inspection_perception_experiment.py \
        --templates data/templates \
        --sprites data/assets/game_sprites

Additional experiment scripts and recorded campaign histories
should be preserved with the repository's benchmark data.

## 14. Acceptance criteria

| Criterion | Status |
|---|---|
| Original production scene regressions | Passed |
| Recorded multiview pig regressions | Passed |
| Shared response equivalence | Passed |
| Score calibration replay | Passed |
| First autonomous three-star victory | Passed |
| Automatic level progression | Passed |
| Loaded-bird recovery on all failed frames | Incomplete |
| Cross-level perception reliability | Incomplete |
| Independent OCR evaluation | Pending |
| Consecutive autonomous mastery | Pending |
| Final post-recovery full test suite | Unconfirmed |

Phase 6.7 is not yet complete.
