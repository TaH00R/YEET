# Benchmarks

## Environment

- OS: CachyOS Linux
- CPU: Intel Core i5-13420H
- Python: 3.12.16
- Environment manager: uv
- Testing: pytest
- Linting and formatting: Ruff

All benchmarks use synthetic workloads unless otherwise specified.

## 1. Collision-aware trajectory search

The FAST search configuration was benchmarked before and after collision engine optimization.

| Obstacles | Original median | Optimized median | Speedup |
|---:|---:|---:|---:|
| 0 | 6.245 ms | 3.044 ms | 2.05x |
| 10 | 45.314 ms | 9.061 ms | 5.00x |
| 25 | 87.902 ms | 14.580 ms | 6.03x |
| 50 | 179.719 ms | 23.645 ms | 7.60x |
| 100 | 392.795 ms | 42.281 ms | 9.29x |

### Tail latency

100-obstacle workload:

| Metric | Before | After |
|---|---:|---:|
| P99 latency | 511.508 ms | 43.687 ms |

P99 improvement: 11.71x.

### Profiling

50-obstacle workload over 20 searches:

| Metric | Before | After |
|---|---:|---:|
| Profiled runtime | 12.239 s | 1.281 s |
| Function calls | 50,273,541 | 5,595,841 |
| Quadratic root calculations | 1,008,400 | 14,640 |
| Bounding-box expansions | 515,140 | 11,940 |

### Correctness

The optimized implementation preserved the reported results of the reference workload.

- Evaluated trajectories: 547
- Blocked trajectories: 158
- Best miss distance: 46.215254 px

Randomized differential testing was performed to validate collision pruning and prepared collision scenes.

### Conclusions

Continuous collision detection was the dominant trajectory search bottleneck.

The largest improvements came from reducing unnecessary narrow-phase collision calculations, precomputing expanded bounding boxes and reusing collision scenes.

The exact narrow-phase solver was preserved.

## 2. Material damage

Normalized projectile mass and target area were used to compare the provisional material damage models.

| Material | Estimated destruction speed |
|---|---:|
| Ice | 213.3 px/s |
| Wood | 296.5 px/s |
| Stone | 414.5 px/s |
| TNT | 134.8 px/s |
| Terrain | Indestructible |

The model produces the intended relative resistance differences between materials.

These thresholds are theoretical and have not been calibrated against actual gameplay.

## 3. Structural support analysis

Synthetic vertical towers were used to measure graph construction and structural target ranking.

| Blocks | Nodes | Edges | Graph build | Target ranking |
|---:|---:|---:|---:|---:|
| 10 | 11 | 10 | 0.103 ms | 0.075 ms |
| 25 | 26 | 25 | 0.476 ms | 0.195 ms |
| 50 | 51 | 50 | 1.743 ms | 0.618 ms |
| 100 | 101 | 100 | 6.907 ms | 2.129 ms |
| 250 | 251 | 250 | 42.249 ms | 11.989 ms |

### Structural target correctness

| Blocks | Best target | Affected blocks | Affected pigs | Structural value |
|---:|---:|---:|---:|---:|
| 10 | 1 | 9 | 1 | 19 |
| 25 | 1 | 24 | 1 | 34 |
| 50 | 1 | 49 | 1 | 59 |
| 100 | 1 | 99 | 1 | 109 |
| 250 | 1 | 249 | 1 | 259 |

All experiments correctly identified the bottom block as the most structurally valuable target.

Graph construction currently uses pairwise support checks and exhibits approximately quadratic scaling.

## 4. Structural load distribution

A platform was placed on a central pillar. An additional block was moved horizontally across the platform to measure the influence of material mass on stability.

Support region: 40–60 px.

Stability tolerance: 1 px.

### Combined center of mass

| Load position | Ice | Wood | Stone |
|---:|---:|---:|---:|
| 0 px | 35.35 | 30.91 | 23.75 |
| 20 px | 43.72 | 41.82 | 38.75 |
| 35 px | 50.00 | 50.00 | 50.00 |
| 50 px | 56.28 | 58.18 | 61.25 |
| 70 px | 64.65 | 69.09 | 76.25 |

### Stability results

| Load position | Ice | Wood | Stone |
|---:|---|---|---|
| 0 px | Unstable | Unstable | Unstable |
| 20 px | Stable | Stable | Unstable |
| 35 px | Stable | Stable | Stable |
| 50 px | Stable | Stable | Unstable |
| 70 px | Unstable | Unstable | Unstable |

Total loaded platform masses:

- Ice: 34.40
- Wood: 44.00
- Stone: 80.00

Observed individual analysis runtimes ranged from 13.22 to 37.95 microseconds.

Heavier materials produced larger center-of-mass displacement and destabilized the structure more easily.

## 5. Falling debris damage

Different materials were dropped onto an identical wooden target.

Gravity: 233.456866 px/s².

| Falling distance | Impact speed | Ice damage | Wood damage | Stone damage |
|---:|---:|---:|---:|---:|
| 25 px | 108.04 px/s | 0.100 | 0.133 | 0.190 |
| 50 px | 152.79 px/s | 0.199 | 0.266 | 0.379 |
| 100 px | 216.08 px/s | 0.398 | 0.531 | 0.759 |
| 200 px | 305.59 px/s | 0.797 | 1.062 | 1.517 |
| 400 px | 432.16 px/s | 1.593 | 2.124 | 3.035 |
| 800 px | 611.17 px/s | 3.187 | 4.249 | 6.070 |

A damage ratio of at least 1.0 indicates predicted destruction.

### Estimated destruction heights

| Falling material | Minimum falling distance |
|---|---:|
| Ice | 251.0 px |
| Wood | 188.3 px |
| Stone | 131.8 px |

All materials fall at identical speeds for the same falling distance. Differences in damage arise from mass and collision energy dissipation.

## 6. Pig damage

All six pig variants were evaluated using a unit-mass projectile against a pig with a bounding-box area of 100 px².

### Damage ratios

| Speed | Small | Medium | Large | Helmeted | King |
|---:|---:|---:|---:|---:|---:|
| 50 px/s | 0.144 | 0.105 | 0.079 | 0.048 | 0.039 |
| 100 px/s | 0.574 | 0.420 | 0.314 | 0.193 | 0.156 |
| 150 px/s | 1.292 | 0.945 | 0.707 | 0.435 | 0.350 |
| 200 px/s | 2.297 | 1.680 | 1.257 | 0.773 | 0.622 |
| 250 px/s | 3.590 | 2.625 | 1.964 | 1.209 | 0.972 |
| 300 px/s | 5.169 | 3.780 | 2.829 | 1.740 | 1.400 |
| 400 px/s | 9.190 | 6.720 | 5.029 | 3.094 | 2.488 |
| 500 px/s | 14.359 | 10.500 | 7.857 | 4.834 | 3.888 |

The unknown variant uses the same parameters as the medium variant.

### Estimated elimination thresholds

| Variant | Minimum impact speed |
|---|---:|
| Small | 132.0 px/s |
| Medium | 154.3 px/s |
| Large | 178.4 px/s |
| Helmeted | 227.4 px/s |
| King | 253.6 px/s |
| Unknown | 154.3 px/s |

These thresholds reflect the provisional resistance parameters, not experimentally measured pig health.

## 7. Unified destruction simulation

A wooden pillar supports a stone platform above a pig.

The initial projectile strikes the wooden pillar. If the pillar is destroyed, the platform falls and potentially eliminates the pig.

| Impact speed | Destroyed blocks | Fallen blocks | Eliminated pigs | Reward | Runtime |
|---:|---:|---:|---:|---:|---:|
| 100 px/s | 0 | 0 | 0 | 0 | 63.50 us |
| 200 px/s | 0 | 0 | 0 | 0 | 39.33 us |
| 400 px/s | 0 | 0 | 0 | 0 | 28.20 us |
| 800 px/s | 1 | 1 | 1 | 5,600 | 63.80 us |
| 1,200 px/s | 1 | 1 | 1 | 5,600 | 62.49 us |
| 2,000 px/s | 1 | 1 | 1 | 5,600 | 53.04 us |

- Average runtime: 51.73 us
- Average successful chain reaction runtime: 59.78 us
- Successful chain reaction rounds: 1
- Secondary impacts per successful reaction: 1

Increasing impact speed beyond the required destruction threshold did not increase the predicted reward.

Maximum impact velocity is therefore not necessarily the optimal strategic objective.

## 8. Strategic shot ranking

Median latency over 20 runs using synthetic candidate impact descriptions.

| Candidates | Productive | Median latency | Throughput |
|---:|---:|---:|---:|
| 10 | 4 | 0.240 ms | 41,698 shots/s |
| 50 | 33 | 1.522 ms | 32,853 shots/s |
| 100 | 67 | 3.019 ms | 33,126 shots/s |
| 250 | 167 | 7.668 ms | 32,605 shots/s |
| 500 | 337 | 15.445 ms | 32,373 shots/s |
| 1,000 | 673 | 31.882 ms | 31,365 shots/s |

### Selected actions

| Metric | 10 candidates | 50+ candidates |
|---|---:|---:|
| Best candidate ID | 2 | 20 |
| Target ID | 3 | 1 |
| Impact speed | 174 px/s | 840 px/s |
| Pigs eliminated | 1 | 1 |
| Blocks destroyed | 0 | 1 |
| Predicted reward | 5,000 | 5,600 |
| Strategic utility | 4,970 | 5,575 |

Increasing the candidate pool allowed the planner to discover an indirect structural attack with a 12% higher predicted reward.

This benchmark excludes trajectory generation.

## 9. End-to-end strategic planning

The complete planning pipeline was benchmarked from represented world geometry to selected slingshot controls.

Median latency over five runs:

| Structures | Entities | Reachable targets | Trajectories | Blocked | Candidates | Latency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 2 | 1,677 | 343 | 6 | 18.982 ms |
| 3 | 9 | 6 | 5,367 | 1,655 | 18 | 75.976 ms |
| 5 | 15 | 10 | 9,135 | 3,157 | 30 | 146.269 ms |
| 10 | 30 | 20 | 18,669 | 7,814 | 59 | 387.261 ms |

### Selected shot: 30 entities

| Parameter | Result |
|---|---:|
| Target ID | 25 |
| Pullback distance | 58.000 px |
| Pullback angle | 43.600 degrees |
| Impact speed | 570.795 px/s |
| Flight duration | 3.369 s |
| Pigs eliminated | 1 |
| Blocks destroyed | 1 |
| Predicted reward | 5,600 |
| Strategic utility | 5,515.78 |

The planner evaluated nearly 19,000 trajectories in under 400 ms.

The smaller workloads selected block-destruction shots without predicted pig eliminations. This indicates that candidate coverage and damage calibration require further investigation.

All workloads use synthetic launch parameters and world geometry.

## 10. Test suite

| Milestone | Passing tests |
|---|---:|
| Start of Day 4 | 1,141 |
| Collision-aware trajectory search | 1,176 |
| Collision pruning | 1,222 |
| Prepared collision scenes | 1,228 |
| Material and impact mechanics | 1,249 |
| Structural support graph | 1,256 |
| Center-of-mass stability | 1,262 |
| Structural load distribution | 1,267 |
| Falling debris | 1,273 |
| Pig damage | 1,279 |
| Destruction simulation | 1,285 |
| Strategic shot ranking | 1,297 |
| End-to-end strategic planning | 1,302 |

Final result:

```
1302 passed in 1.95s
```

Tests added: 161.

Ruff linting and formatting completed successfully.

## Reproduction

```bash
uv run ruff check src tests benchmarks
uv run ruff format --check src tests benchmarks
uv run pytest -q

uv run python benchmarks/trajectory_search_experiment.py
uv run python benchmarks/material_damage_experiment.py
uv run python benchmarks/structural_analysis_experiment.py
uv run python benchmarks/structural_load_experiment.py
uv run python benchmarks/falling_damage_experiment.py
uv run python benchmarks/pig_damage_experiment.py
uv run python benchmarks/destruction_experiment.py
uv run python benchmarks/shot_ranking_experiment.py
uv run python benchmarks/strategic_planner_experiment.py
```

## Final results

- Collision search speedup: up to 9.29x.
- Collision search P99 improvement: 11.71x.
- Strategic ranking throughput: 31,365 candidates/s at 1,000 candidates.
- End-to-end planning latency: 387.261 ms for 30 entities.
- Maximum evaluated trajectories in the final benchmark: 18,669.
- Total passing tests: 1,302.

Synthetic benchmarks demonstrate implementation behavior and performance, not real-game prediction accuracy.