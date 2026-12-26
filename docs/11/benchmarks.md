# Benchmark Results

**Date:** December 25–26, 2026
**Project:** YEET

All flight measurements come from smoke trails recorded in
earlier live trials. The game itself is the reference.

## 1. Regression Growth

| Milestone | Passing tests |
|---|---:|
| End of Day 15 | 5128 |
| Mixed-bird perception and inventory fixes | 5258 |
| Split calibration and input quantization | 5270 |
| Campaign resume, targets and split search | 5285 |
| Loaded-bird consensus and safe retries | 5292 |
| Pig access and focus rules | 5294 |
| Loaded-bird fragment fix | 5300 |
| Buried birds and shared ability scoring | 5302 |
| Fixed dash speed and verification | 5315 |

Execution time: 12 to 24 seconds, depending on other load.

## 2. Launch Error

Root-mean-square distance between predicted path and recorded
trail, per distinct pullback at camera scale 0.80–0.82.

| Model | Shots | Median (px) | p75 (px) | p90 (px) |
|---|---:|---:|---:|---:|
| Commanded pullback (previous) | 38 | 10.5 | 17.1 | 31.4 |
| Delivered pullback (current) | 38 | 6.5 | 11.9 | 22.2 |
| Refitted launch constants, 6-fold | 38 | 5.9 | 14.8 | 24.1 |

Refitting gave no reliable gain, so the existing launch
calibration was kept.

At scale 0.90, which uses older recordings, the median rose from
11.7 to 14.9 px while p75 fell from 35.1 to 24.5 px. At scale
1.00 the median fell from 7.3 to 5.2 px.

Three shots from trial v6 remain about 30 px off and unexplained.

## 3. Live Launch Error After the Fix

Median trail distance from the planned path for all 21 shots fired
in the Day 17 trials.

| Bird | Shots | Median error (px) |
|---|---:|---:|
| Blues | 8 | 2.7 |
| Chuck | 9 | 4.8 |
| Red | 4 | 3.5 |
| All | 21 | 3.2 |

Eighteen shots were within 5 px. The worst was 18.2 px. All but one
used the same camera scale, so this does not cover other zooms.

## 4. Split Model Selection

Total truncated squared error over seven recorded splits, with the
split point anchored to the observed smoke puff. Lower is better.

| Model | Best setting | Error |
|---|---|---:|
| Constant angle | 14° with 16 px offset | 25698 |
| Constant impulse, no offset | 90 px/s | 24567 |
| Constant impulse with offset | 82 px/s and 12 px | 18538 |

The error changes by less than 1% between 80 and 86 px/s.

Once launch velocity is known, trail dots lie 1.2–1.8 px RMS from
the corrected model across the six flights used as fixtures.

Starting from the planned launch instead, the median distance did
not improve (8.9 to 9.2 px). Launch error dominated, which led to
the delivered-pullback change.

## 5. Chuck Dash

| Recording | Before (px/s) | After (px/s) | Ratio |
|---|---:|---:|---:|
| Day 15 autonomous, shot 2 | 477 | 684 | 1.43 |
| Day 15 experimental v2 | 502 | 675 | 1.34 |
| v5, attempt 1, shot 2 | 475 | 706 | 1.49 |
| v5, attempt 2, shot 3 | 423 | 702 | 1.66 |

| Model | Mean | Relative spread |
|---|---:|---:|
| Fixed speed | 692 px/s | 1.8% |
| Fixed ratio | 1.48 | 7.7% |

Three other dashes hit something too soon to measure.

## 6. Loaded-Bird Recognition

Recorded frames from the first three Day 17 trials with Chuck on
the slingshot, at the small camera scale.

| Version | Read as Chuck | Read as Bubbles |
|---|---:|---:|
| Before | 12 | 5 |
| After | 17 | 0 |

## 7. Live Timing

Across the 21 shots, median planning time was 2.2 s and the longest
was 5.9 s. Trial v5 averaged 47 s per shot, including perception,
flight, settling and confirmation.
