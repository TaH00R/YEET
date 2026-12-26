# Benchmark Results

**Date:** December 26, 2026
**Project:** YEET

Measured on 155 shots of the page 1 campaign unless stated.
Reproduce with `scripts/baseline_report.py`.

## 1. Regression Growth

| Milestone | Passing tests |
|---|---:|
| End of Day 17 | 5315 |
| Hills, turned pigs, plumage and sequence memory | 5393 |
| Dash gain rule | 5398 |
| Aim correction | 5408 |
| Command line, v1.0.0 | 5417 |

## 2. Launch Error

Median distance between the trail and the planned path, without aim
correction. 150 of 155 shots left a measurable trail.

| Bird | Shots | Median (px) | p90 (px) | Within 5 px |
|---|---:|---:|---:|---:|
| Red | 93 | 4.0 | 9.6 | 63% |
| Blues | 31 | 6.9 | 9.2 | 19% |
| Chuck | 26 | 6.1 | 9.4 | 38% |
| All | 150 | 5.0 | 9.5 | 50% |

The Day 17 figure of 3.2 px came from 21 shots, nearly all at one
camera scale. This set covers 18 levels.

## 3. Aim Correction Offline

Each of 128 shots was corrected using only earlier shots on the same
level. The method was chosen on these recordings, so this is not a
held-out result.

| Measure | Uncorrected | Corrected |
|---|---:|---:|
| Median (px) | 5.2 | 3.5 |
| p90 (px) | 9.6 | 7.4 |
| Within 5 px | 48% | 69% |

## 4. Plumage Check

| Recorded boxes | Count | Blue plumage share |
|---|---:|---|
| Blue birds | 63 | at least 0.031 |
| Other objects | 182 | at most 0.011 |
| Empty slingshots | - | 0 |

## 5. Timing

| Stage | Median | p95 | Maximum |
|---|---:|---:|---:|
| Planning | 1.19 s | 3.95 s | 12.25 s |
| Complete worker | 55.8 s | 85.0 s | 110.5 s |
