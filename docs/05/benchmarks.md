# Benchmarks

## 1. Environment

| Component | Configuration |
|---|---|
| Operating system | CachyOS Linux |
| Desktop environment | Hyprland / HyDE |
| Processor | Intel Core i5-13420H |
| Python | 3.12.16 |
| Environment manager | uv |
| Game environment | Wine / XWayland |
| Capture resolution | 1840 × 1053 |

All results are local measurements.

## 2. Regression suite

| Milestone | Passing tests |
|---|---:|
| Day 04 baseline | 1,491 |
| Material reconstruction | 1,887 |
| Live agent integration | 1,904 |
| Outcome recognition | 2,224 |
| Autonomous navigation | 2,257 |
| Adaptive optimization | 2,310 |
| Cross-scale physics | 2,454 |
| Hybrid pig recognition | 2,477 |
| Rigid-body foundation | 2,514 |
| Extended collision geometry | 2,596 |
| Dynamic simulation | 2,647 |
| Dynamic destruction | 2,674 |
| Dynamic ranking | 2,703 |

| Metric | Result |
|---|---:|
| New passing tests | 1,212 |
| Test suite growth | 81.29% |
| Final regression runtime | 5.31 s |

## 3. Material reconstruction

| Metric | Result |
|---|---:|
| Reference levels | 9 |
| Initial proposals | 666 |
| Rectangle proposals | 508 |
| Proposals after seam splitting | 680 |
| Detected seams | 172 |
| Median material pipeline latency | 24.846 ms |
| Accelerated decomposition latency | 2.529 ms |
| Median paired decomposition speedup | 66.77× |
| Pixel-identical agreement | 9/9 levels |

The decomposition speedup does not represent an end-to-end perception speedup.

## 4. Launch calibration

| Metric | Result |
|---|---:|
| Shared gravity | 233.456866 px/s² |
| Launch-position model RMSE | 4.226 px |
| Corrected shot 004 trajectory RMSE | 6.450 px |
| Corrected shot 005 trajectory RMSE | 6.2445 px |

Launch-position RMSE and trajectory RMSE measure different prediction errors.

## 5. Adaptive optimization — Level 001

### Initial autonomous experiment

| Metric | Result |
|---|---:|
| Attempts | 10 |
| Victories | 10 |
| Launches | 13 |
| Restarts | 9 |
| Three-star mastery | No |

### Adaptive trajectory experiment

| Metric | Result |
|---|---:|
| Attempts | 14 |
| Launches | 15 |
| Restarts | 13 |
| Runtime | 393.370 s |
| Winning pullback | 59.0 px |
| Winning angle | 17.2° |
| Winning score | 32,800 |
| Birds consumed in winning attempt | 1 |
| Stars | 3 |

Run: `data/gameplay/adaptive_v2_20261216_085122`

## 6. Cross-scale gameplay — Level 002

| Metric | Result |
|---|---:|
| Camera scale | 0.90 |
| Attempts | 11 |
| Recorded victories before final result | 10 |
| Final pullback | 49.2 px |
| Final angle | 31.1° |
| Final stars | 3 |
| Final score | Unavailable |
| Verification | Manually confirmed |

The final attempt encountered a late terminal outcome during camera recovery.

The three-star result was manually confirmed but not preserved as a complete machine-readable outcome.

Run: `data/gameplay/generalization_v2_20261216_091457`

## 7. Hybrid pig recognition

### Detection results

| Image | Expected | Baseline | Hybrid |
|---|---:|---:|---:|
| Level 003 initial | 2 | 0 | 2 |
| Level 003 damaged | 1 | 0 | 1 |
| Playing reference | 1 | 1 | 1 |
| State reference | 1 | 1 | 1 |
| Total | 5 | 2 | 5 |

### Latency

| Image | Baseline | Hybrid |
|---|---:|---:|
| Level 003 initial | 6.458 ms | 503.350 ms |
| Level 003 damaged | 6.377 ms | 510.507 ms |
| Playing reference | 7.765 ms | 541.076 ms |
| State reference | 19.684 ms | 691.399 ms |
| Mean of medians | 10.071 ms | 561.583 ms |

### Recovered pig diagnostics

| Metric | Result |
|---|---:|
| Masked correlation | 0.8216 |
| Unmasked correlation | 0.7028 |
| Green coverage | 92.81% |
| Previous threshold | 0.85 |
| Updated threshold | 0.80 |

All four regression images produced their expected pig counts.

These are selected development samples rather than an independent accuracy dataset. Live recognition remains inconsistent.

## 8. Collision geometry

### Broad-phase filtering

| Bodies | Possible pairs | Candidate pairs | Actual collisions | Contacts |
|---:|---:|---:|---:|---:|
| 16 | 120 | 0 | 0 | 0 |
| 32 | 496 | 3 | 2 | 2 |
| 64 | 2,016 | 9 | 6 | 8 |
| 128 | 8,128 | 40 | 25 | 32 |
| 256 | 32,640 | 185 | 137 | 179 |
| 512 | 130,816 | 650 | 480 | 623 |

### Runtime comparison

| Bodies | Brute force | Sweep-and-prune | Speedup |
|---:|---:|---:|---:|
| 16 | 0.0936 ms | 0.0903 ms | 1.037× |
| 32 | 0.1631 ms | 0.1452 ms | 1.123× |
| 64 | 0.4377 ms | 0.3472 ms | 1.261× |
| 128 | 1.1149 ms | 0.7450 ms | 1.497× |
| 256 | 3.1687 ms | 1.7137 ms | 1.849× |
| 512 | 10.7582 ms | 3.8011 ms | 2.830× |

### Complete collision pipeline

| Bodies | Runtime |
|---:|---:|
| 16 | 0.0906 ms |
| 32 | 0.1691 ms |
| 64 | 0.6083 ms |
| 128 | 2.0350 ms |
| 256 | 7.9470 ms |
| 512 | 25.6100 ms |

Broad-phase pair agreement: 100%.

At 512 bodies, 99.50% of possible pairs were rejected before narrow-phase testing.

These benchmarks use randomly distributed bodies rather than densely stacked structures.

## 9. Dynamic simulation

### Performance

| Scenario | Duration | Steps | Substeps | Runtime | Real-time factor |
|---|---:|---:|---:|---:|---:|
| Free fall | 2.0 s | 240 | 240 | 20.357 ms | 98.248× |
| Rolling slope | 2.0 s | 240 | 240 | 49.207 ms | 40.644× |
| Stacked blocks | 2.0 s | 240 | 240 | 675.232 ms | 2.962× |
| Collision chain | 0.5 s | 60 | 60 | 7.256 ms | 68.909× |
| Structure impact | 2.0 s | 240 | 240 | 546.922 ms | 3.657× |
| High-speed impact | 0.2 s | 24 | 152 | 4.165 ms | 48.016× |

### Collision statistics

| Scenario | Candidates | Manifolds | Events | Maximum penetration |
|---|---:|---:|---:|---:|
| Free fall | 134 | 134 | 1 | 0.8072 px |
| Rolling slope | 240 | 240 | 240 | 0.0576 px |
| Stacked blocks | 1,200 | 1,200 | 0 | 0.3495 px |
| Collision chain | 181 | 181 | 4 | 1.6667 px |
| Structure impact | 1,402 | 1,382 | 157 | 0.9805 px |
| High-speed impact | 23 | 23 | 1 | 0.0882 px |

The adaptive substep limit was not reached in any benchmark scenario.

### Free-fall validation

| Metric | Result |
|---|---:|
| Body radius | 8 px |
| Final center height | 7.950 px |
| Final vertical velocity | 0.000 px/s |

### Rolling-slope validation

| Metric | Result |
|---|---:|
| Final position | (168.748, 26.750) |
| Final velocity | (124.034, -62.017) |
| Angular velocity | -13.9477 rad/s |
| Initial energy | 166,117.2078 |
| Final energy | 165,789.0796 |
| Energy reduction | Approximately 0.20% |

### Stacked-block stability

| Block | Final height | Final angle |
|---:|---:|---:|
| 1 | 4.978 px | 0.0042 rad |
| 2 | 14.951 px | 0.0107 rad |
| 3 | 24.928 px | 0.0166 rad |
| 4 | 34.925 px | 0.0218 rad |
| 5 | 44.886 px | 0.0198 rad |

The stack remained upright, although the highest block retained a downward velocity of 2.760 px/s.

### Elastic collision chain

| Metric | Result |
|---|---:|
| Initial kinetic energy | 40,000 |
| Final kinetic energy | 40,000 |
| Initial projectile velocity | 200 px/s |
| Final body velocity | 200 px/s |
| Measured energy loss | 0 |

### Structure impact

| Metric | Result |
|---|---:|
| Initial mechanical energy | 448,508.2146 |
| Final mechanical energy | 180,762.1615 |
| Block displacement | Observed |
| Block rotation | Observed |

### High-speed impact

| Metric | Result |
|---|---:|
| Projectile speed | 1,500 px/s |
| Projectile radius | 3 px |
| Wall thickness | 3 px |
| Final projectile position | -4.450 px |
| Final velocity | 0 px/s |
| Maximum penetration | 0.0882 px |
| Tunneling observed | No |

Raw results: `data/evaluation/dynamic_simulation.json`

## 10. Dynamic destruction

| Scenario | Runtime | Collision events | Damage events | Blocks destroyed | Pigs eliminated |
|---|---:|---:|---:|---:|---:|
| Direct pig impact | 1.105 ms | 1 | 1 | 0 | 1 |
| Wood impact | 1.368 ms | 1 | 1 | 1 | 0 |
| Ice impact | 1.347 ms | 1 | 1 | 1 | 0 |
| Stone impact | 1.326 ms | 1 | 1 | 1 | 0 |
| Resting pig | 29.538 ms | 0 | 0 | 0 | 0 |
| Rolling impact | 99.414 ms | 488 | 2 | 0 | 1 |
| Collision chain | 1.644 ms | 2 | 1 | 0 | 1 |

### Elimination measurements

| Scenario | Approach speed | Normal impulse |
|---|---:|---:|
| Direct impact | 500.000 px/s | 454.545 |
| Rolling-object impact | 136.553 px/s | 128.019 |
| Indirect collision chain | 500.000 px/s | 454.545 |

The resting pig was correctly preserved.

The rolling scenario generated 488 collision events but only two damage evaluations.

All three tested materials were destroyed under a strong impact. Relative material resistance requires additional calibration.

Raw results: `data/evaluation/dynamic_destruction.json`

## 11. Synthetic dynamic ranking

Each experiment evaluated five candidate trajectories.

| Pigs | Blocks | Runtime | Eliminated pigs | Destroyed blocks |
|---:|---:|---:|---:|---:|
| 1 | 0 | 53.843 ms | 1 | 0 |
| 3 | 5 | 230.093 ms | 3 | 5 |
| 5 | 15 | 850.833 ms | 5 | 3 |
| 5 | 30 | 1,298.933 ms | 5 | 3 |

The deliberately constructed analytical utilities favored a 45-degree shot.

Dynamic ranking selected the zero-degree shot in every synthetic scene.

All scenarios used zero gravity to isolate ranking behavior. These experiments establish functionality rather than superiority over the actual analytical planner.

Raw results: `data/evaluation/dynamic_ranking.json`

## 12. Live dynamic ranking

### Scene configuration

| Metric | Result |
|---|---:|
| Game level | 003 |
| Camera scale | 0.90 |
| Canonical resolution | 2045 × 1170 |
| Birds | 4 |
| Pigs | 2 |
| Detected blocks | 12 |
| Considered blocks | 9 |
| Rejected blocks | 3 |
| Searched targets | 11 |
| Analytical trajectories | 6,683 |
| Generated candidates | 18 |
| Simulated candidates | 5 |

### Candidate results

| Target | Distance | Angle | Analytical utility | Dynamic utility | Combined utility |
|---:|---:|---:|---:|---:|---:|
| 5 | 52.8 | 36.4° | 4,936.6 | 19,936.6 | 15,436.6 |
| 6 | 53.8 | 49.6° | 4,919.8 | 4,919.8 | 4,919.8 |
| 18 | 60.2 | 21.8° | 460.2 | 5,460.2 | 3,960.2 |
| 15 | 63.4 | 29.8° | 444.4 | 944.4 | 794.4 |
| 8 | 82.2 | 25.2° | 445.6 | 445.6 | 445.6 |

### Predicted destruction

| Target | Pigs eliminated | Blocks destroyed |
|---:|---:|---:|
| 5 | 2 | 0 |
| 6 | 1 | 0 |
| 18 | 1 | 1 |
| 15 | 0 | 2 |
| 8 | 0 | 1 |

### Runtime

| Component | Runtime |
|---|---:|
| Analytical planning | 143.034 ms |
| Dynamic ranking | 38,223.953 ms |
| Relative runtime | Approximately 267.24× |

No spontaneous destruction occurred in the baseline simulation.

The analytical and dynamic planners recommended the same trajectory.

Run: `data/gameplay/dynamic_verified_20261216_100108`

## 13. Live prediction validation

### Launch parameters

| Metric | Result |
|---|---:|
| Canonical pullback | 52.8 px |
| Screen pullback | 47.52 px |
| Launch angle | 36.4° |
| Predicted flight time | 2.537625 s |
| Predicted impact speed | 483.720856 px/s |
| Simulation duration | 4.037625 s |

### Runtime

| Component | Runtime |
|---|---:|
| Analytical planning | 101.870 ms |
| Baseline simulation | 2,666.498 ms |
| Candidate simulation | 5,343.994 ms |
| Total dynamic ranking | 8,010.503 ms |

### Prediction comparison

| Metric | Analytical | Dynamic | Actual |
|---|---:|---:|---:|
| Eliminated pigs | 1 | 2 | 2 |
| Level completion | No | Yes | Yes |
| Birds consumed | 1 | 1 | 1 |
| Score | N/A | N/A | 40,260 |
| Stars | N/A | N/A | 2 |

| Recognition metric | Result |
|---|---:|
| Score confidence | 0.889344 |
| Completion confidence | 0.994994 |
| Outcome | Victory |
| Recommended action | Retry |

The dynamic model successfully predicted level completion.

Because both planners selected the same trajectory, this experiment does not demonstrate improved action selection or three-star performance.

Run: `data/gameplay/dynamic_live_20261216_100338/report.json`

## 14. Autonomous mastery — Level 003

Dynamic ranking was disabled for this experiment.

| Attempt | Distance | Angle | Launches | Score | Stars |
|---:|---:|---:|---:|---:|---:|
| 1 | 52.2 | 41.4° | 2 | 32,410 | 2 |
| 2 | 52.2 | 40.9° | 2 | 32,420 | 2 |
| 3 | 52.2 | 40.4° | 4 | Defeat | — |
| 4 | 54.0 | 54.0° | 1 | 40,220 | 2 |
| 5 | 54.0 | 53.5° | 1 | 40,320 | 2 |
| 6 | 54.0 | 53.0° | 1 | 40,290 | 2 |
| 7 | 54.0 | 52.5° | 1 | 40,280 | 2 |
| 8 | 67.5 | 65.0° | 1 | 40,900 | 2 |
| 9 | 67.5 | 64.5° | 1 | 41,090 | 3 |

### Final results

| Metric | Result |
|---|---:|
| Attempts | 9 |
| Total launches | 14 |
| Victories | 8 |
| Defeats | 1 |
| Restarts | 8 |
| Three-star victories | 1 |
| Initial successful score | 32,410 |
| Best score | 41,090 |
| Score improvement | 26.78% |
| Winning birds consumed | 1 of 4 |
| Automatic advancement | Successful |

Next-level navigation confidence: 1.0000.

Run: `data/gameplay/day5_final_20261216_100458`

## 15. Level 004 failure analysis

| Shot | Distance | Angle | Observed pigs before | Observed pigs after |
|---:|---:|---:|---:|---:|
| 1 | 43.2 px | 29.4° | 2 | 2 |
| 2 | 43.2 px | 29.4° | 2 | 2 |
| 3 | 43.2 px | 29.4° | 2 | 2 |
| 4 | 43.2 px | 29.4° | Unverified | Unverified |

The session was manually terminated after repeated ineffective shot selection.

The available log does not establish the completed outcome of the fourth shot.

The current agent primarily learns between attempts rather than within individual attempts.

## 16. Benchmark reproduction

| Experiment | Script |
|---|---|
| Collision geometry | `benchmarks/rigid_collision_experiment.py` |
| Dynamic simulation | `benchmarks/dynamic_simulation_experiment.py` |
| Dynamic destruction | `benchmarks/dynamic_destruction_experiment.py` |
| Dynamic ranking | `benchmarks/dynamic_ranking_experiment.py` |
| Hybrid pig detection | `benchmarks/hybrid_pig_experiment.py` |
| Pig matching diagnostics | `benchmarks/pig_match_diagnostics.py` |
| Live gameplay | `scripts/play_level.py` |
| Autonomous progression | `scripts/autoplay.py` |

## 17. Final observations

### Validated

- Autonomous gameplay execution.
- Adaptive three-star optimization.
- Cross-scale projectile planning.
- Automatic result recognition.
- Three-star level advancement.
- Rigid-body collision geometry.
- Dynamic terrain simulation.
- Indirect pig elimination.
- Simulation-based candidate ranking.
- One successful live dynamic completion prediction.

### Remaining problems

| Problem | Scheduled development |
|---|---|
| Inconsistent pig detection | Day 06 |
| Incorrect bird inventory | Day 06 |
| Incomplete terrain extraction | Day 06 |
| Uncalibrated physical parameters | Day 07 |
| Repeated ineffective follow-up shots | Day 08 |
| Missing multi-step strategic search | Day 08 |
| Expensive perception and simulation | Day 16 |

Day 05 concludes with 2,703 passing tests, three mastered levels across development sessions and verified automatic advancement to level 004.

The results establish an experimental baseline for subsequent development, not general three-star mastery.