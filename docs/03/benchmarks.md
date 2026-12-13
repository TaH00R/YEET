# Benchmark Results

## Environment

- Platform: Linux x86-64
- Distribution: CachyOS
- Python: 3.12.16
- Test framework: pytest 9.2.0
- Dependency management: uv

## Test suite

| Metric | Start of day | End of day |
|---|---:|---:|
| Passing tests | 808 | 1141 |
| Statement coverage | 88% | 90% |

333 additional tests were implemented during Day 3.

The final test suite completed in 3.21 seconds.

## Physics module coverage

| Module | Coverage |
|---|---:|
| projectile.py | 100% |
| trajectory.py | 100% |
| integration.py | 100% |
| ballistics.py | 100% |
| calibration.py | 99% |
| shared_calibration.py | 98% |
| launch_model.py | 93% |
| shot_planner.py | 95% |
| collision.py | 95% |

## Shared-gravity calibration

| Metric | Result |
|---|---:|
| Recorded flights | 5 |
| Observations | 144 |
| Estimated gravity | 233.456866 px/s² |
| Combined trajectory RMSE | 3.361797 px |

Shared-gravity estimation improved trajectory extrapolation compared with independent gravity estimation, particularly when observations were limited to shorter flight prefixes.

## Automatic tracking

Reference flight evaluation:

| Metric | Result |
|---|---:|
| Manual observations | 40 |
| Automatic observations | 98 |
| Matched observations | 39 |
| Matched-frame recall | 97.50% |
| Localization RMSE | 3.244275 px |
| Median localization error | 2.698049 px |
| Maximum localization error | 7.318831 px |
| Within 5 px | 92.31% |

Independent localization accuracy was evaluated on one reference flight.

## Launch model comparison

Final dataset: 27 accepted launch configurations.

| Model | Training RMSE (px/s) | Validation RMSE (px/s) |
|---|---:|---:|
| Linear | 83.345972 | 88.911248 |
| Axis-specific | 83.079361 | 91.418691 |
| Saturating | 13.225944 | 13.404103 |
| Rotated saturating | 11.056592 | 11.505789 |

Validation used leave-one-out cross-validation.

The rotated saturating model was selected based on validation velocity RMSE.

## Selected launch model parameters

| Parameter | Value |
|---|---:|
| Gain | 8.884686 |
| Maximum speed | 541.965841 px/s |
| Saturation distance | 61 px |
| Rotation | 0.928911° |
| Median validation angular error | 1.047126° |
| Median validation speed error | 5.747413 px/s |
| Training time | 13.746938 ms |

## First autonomous targeted shot

| Metric | Result |
|---|---:|
| Target | (1000, 600) |
| Planned pullback | 46.02 px |
| Planned angle | 48.91° |
| Predicted miss | 0.005366 px |
| Actual interpolated vertical miss | 13.034932 px |
| Planning latency | 10.289961 ms |
| Automatic observations | 62 |
| Trajectory fitting RMSE | 1.388983 px |

The small predicted miss represents optimization error within the model and should not be interpreted as real-world targeting accuracy.

## Collision detection benchmark

Configuration:

- 100 projectile queries per obstacle count
- Five timed iterations
- Synthetic randomly distributed stationary obstacles
- Five-second trajectory horizon
- Projectile radius of 10 pixels
- Median per-query latency

| Obstacles | Reference (µs/query) | Optimized (µs/query) | Speedup |
|---:|---:|---:|---:|
| 10 | 43.739 | 4.123 | 10.61× |
| 100 | 460.716 | 34.719 | 13.27× |
| 1000 | 4311.111 | 372.658 | 11.57× |
| 10000 | 40689.986 | 3130.585 | 13.00× |

### Throughput and filtering

| Obstacles | Queries/sec | Broad-phase rejection | Queries with collisions | Mismatches |
|---:|---:|---:|---:|---:|
| 10 | 242528.90 | 100.00% | 0 | 0 |
| 100 | 28802.81 | 95.88% | 15 | 0 |
| 1000 | 2683.42 | 94.44% | 93 | 0 |
| 10000 | 319.43 | 94.54% | 100 | 0 |

All benchmark outputs matched the exhaustive reference implementation.

The 10-obstacle workload contained no actual collisions.

Both implementations share the same narrow-phase intersection algorithm, so their agreement validates broad-phase filtering rather than independently proving narrow-phase correctness.

These are synthetic benchmark results and should not be interpreted as complete real-game simulation throughput.

## Reproduction

```bash
uv run ruff check src tests scripts benchmarks
uv run pytest -q --cov=yeet --cov-report=term-missing

uv run python benchmarks/launch_model_experiment.py
uv run python benchmarks/collision_experiment.py --queries 100 --iterations 5
```

Launch-model reproduction requires the collected calibration dataset.

## Conclusion

The physics subsystem provides a tested foundation for trajectory prediction, launch calibration, autonomous targeting and continuous collision detection.

Further work is required to validate real-world collisions, simulate structural interactions and optimize gameplay scores.