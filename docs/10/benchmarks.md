# Benchmark Results

**Date:** December 24–26, 2026
**Project:** YEET

## 1. Environment

| Component | Configuration |
|---|---|
| CPU | Intel Core i5-13420H |
| GPU | NVIDIA RTX 4050 |
| Operating system | CachyOS Linux |
| Desktop compositor | Hyprland |
| Python | 3.12.16 |
| Environment manager | uv |
| Game runtime | Wine |

Ability planning benchmarks execute using the existing
CPU-based analytical planning pipeline.

## 2. Regression Growth

| Milestone | Passing tests |
|---|---:|
| Initial Day 13 state | 4857 |
| Initial ability prediction | 4868 |
| Extended ability prediction | 4899 |
| Ability collision evaluation | 4922 |
| Activation timing search | 4950 |
| Multi-launch planning | 4966 |
| Special ability prediction | 4985 |
| Projectile mass estimation | 5005 |
| Area damage estimation | 5026 |
| Ability-exclusive exploration | 5042 |
| Activation policy | 5064 |

Total ability-related tests introduced across Days 13–14:
207.

Final regression execution time: 10.33 seconds.

All tests passed.

## 3. Day 13 — Ability Planning Benchmark

Scene: Synthetic.

Configuration:

- Ordinary launch candidates: 9
- Evaluated launch candidates: 8
- Coarse activation samples: 16
- Refinement samples: 9
- Refinement rounds: 2
- Repetitions: 5

Ordinary planning latency: 23.814 ms.

| Ability | Predictions | Median (ms) | Maximum (ms) | Predictions/s |
|---|---:|---:|---:|---:|
| None | 8 | 0.809 | 0.914 | 9886.15 |
| Accelerate | 240 | 24.606 | 25.718 | 9753.59 |
| Split | 232 | 36.954 | 38.853 | 6278.13 |
| Explode | 248 | 9.402 | 9.686 | 26378.48 |
| Egg drop | 239 | 17.613 | 18.293 | 13569.54 |
| Boomerang | 234 | 13.818 | 14.246 | 16933.95 |
| Inflate | 248 | 8.802 | 9.384 | 28175.81 |
| Bubble lift | 248 | 24.406 | 27.190 | 10161.27 |

Area-effect damage scoring was disabled.

## 4. Day 13 — Utility Optimization

| Ability | Selected | Utility gain |
|---|---|---:|
| None | No | 0.000 |
| Accelerate | Yes | 2.949 |
| Split | Yes | 19993.828 |
| Explode | No | 0.000 |
| Egg drop | No | 0.000 |
| Boomerang | No | 0.000 |
| Inflate | No | 0.000 |
| Bubble lift | No | 0.000 |

The accelerate improvement primarily reduced flight-time
penalty rather than increasing predicted destruction.

The split prediction produced a direct reward of 15000
and estimated utility of 24982.404.

This corresponds to predicted elimination of all three
pigs in the synthetic benchmark.

These are model predictions, not verified game scores.

## 5. Day 14 — Expanded Planning Benchmark

Scene: Synthetic.

Configuration:

- Ordinary launch candidates: 9
- Shortlisted launches: 8
- Exploratory launches: 15
- Total evaluated launches: 23
- Repetitions: 5
- Experimental explosion budget: 20000
- Experimental Shockwave budget: 15000

Ordinary planning latency: 21.134 ms.

| Ability | Predictions | Shortlist median (ms) | Exploration median (ms) | Total median (ms) | Maximum (ms) |
|---|---:|---:|---:|---:|---:|
| Accelerate | 686 | 22.973 | 28.861 | 53.172 | 56.855 |
| Split | 685 | 35.687 | 44.189 | 79.821 | 84.709 |
| Explode | 700 | 11.176 | 18.435 | 29.611 | 30.582 |
| Shockwave | 692 | 10.016 | 18.421 | 28.465 | 32.999 |
| Egg drop | 691 | 17.954 | 33.975 | 52.057 | 55.134 |
| Boomerang | 679 | 14.488 | 26.777 | 41.142 | 47.225 |
| Inflate | 713 | 9.797 | 18.087 | 27.884 | 29.480 |
| Bubble lift | 709 | 25.752 | 29.449 | 55.279 | 61.351 |

Total median values are measured independently across
complete ability planning runs.

Individual phase medians do not necessarily sum to
the total median.

Initial ordinary planning is excluded from these timings.

## 6. Day 14 — Selected Predictions

| Ability | Activated | Activation time (s) | Direct reward | Area score | Utility |
|---|---|---:|---:|---:|---:|
| Accelerate | Yes | 0.100000 | 5000 | 0 | 4991.524 |
| Split | Yes | 0.338844 | 15000 | 0 | 24982.404 |
| Explode | Yes | 0.459125 | 0 | 6250 | 6238.522 |
| Shockwave | No | N/A | 5000 | 0 | 4988.576 |
| Egg drop | No | N/A | 5000 | 0 | 4988.576 |
| Boomerang | No | N/A | 5000 | 0 | 4988.576 |
| Inflate | No | N/A | 5000 | 0 | 4988.576 |
| Bubble lift | No | N/A | 5000 | 0 | 4988.576 |

Resistance-aware area scoring allowed an activated
explosion to be selected.

The explosion prediction produced fractional area utility
without reporting confirmed pig eliminations.

## 7. Exploration Analysis

All eight tested abilities evaluated 15 additional
exploratory launch trajectories.

The best candidate originated from the original shortlist
in every benchmark run.

No additional utility improvement was observed in this
particular synthetic scene.

Ability-exclusive exploration was independently verified
through a dedicated synthetic regression test.

## 8. Activation Verification

The activation policy was verified against 22 regression
test cases covering:

- Early activation.
- On-time authorization.
- Expired activation windows.
- Duplicate activation.
- Focus loss.
- Shot and bird identity mismatch.
- Terminal and paused states.
- Unconfirmed flight.
- Stale observations.
- Future observations.
- Clock regression.
- Release timestamp uncertainty.

Default activation policy:

| Parameter | Value |
|---|---:|
| Timing tolerance | 35 ms |
| Maximum observation age | 80 ms |
| Collision margin | 30 ms |

These thresholds have not yet been validated under
live gameplay timing conditions.

## 9. Day 15 — Live Gameplay Benchmark

Status: Pending.

Metrics to collect:

- Perception latency.
- Planning latency.
- Release timestamp uncertainty.
- Flight tracking latency.
- Activation timing error.
- Successful ability activations.
- Predicted versus observed outcomes.
- Completed levels.
- Birds consumed.
- Game score and stars.

## 10. Benchmark Interpretation

The analytical planning pipeline remains computationally
efficient in the synthetic benchmark.

The expanded search evaluated approximately 680–713
predictions per ability.

The highest measured ability-planning median was below
80 ms.

Live performance on complex structures remains unverified.

No end-to-end autonomy or three-star mastery claim is
supported by these benchmarks alone.

Execution policy: SHADOW ONLY.