# Benchmark Report

## Environment

- Operating system: CachyOS Linux.
- CPU: Intel Core i5-13420H.
- Python: 3.12.16.
- Environment manager: uv.
- Screenshot dimensions: 1840 × 1053.
- Development dataset: nine Angry Birds gameplay screenshots.

## Regression testing

| Metric | Result |
|---|---:|
| Passing tests | 808 |
| Failed tests | 0 |
| Statement coverage | 88% |
| Executable statements | 2,499 |
| Uncovered statements | 304 |

## Slingshot localization

| Algorithm | PCK@10px | Median level latency |
|---|---:|---:|
| Restricted grayscale matching | 66.7% | 17.07 ms |
| Masked mean-centered correlation | 100% | 68.13 ms |
| Binary silhouette matching | 88.9% | 22.25 ms |
| Adaptive cascade | 100% | 23.66 ms |

Latency values are medians of individual level medians collected in separate runs.

### Adaptive detector accuracy

| Metric | Result |
|---|---:|
| Development images | 9 |
| Accepted detections | 9 |
| Rejected detections | 0 |
| Mean localization error | 4.8397 px |
| RMSE | 5.1100 px |
| Maximum error | 8.0216 px |
| PCK@5px | 44.44% |
| PCK@10px | 100% |
| PCK@20px | 100% |
| Silhouette detections | 8 |
| Masked fallback detections | 1 |

Ground truth represents manually annotated resting bird centers rather than calibrated physical launch origins.

## Multi-level perception

| Level | Bird detections | Pig detections | Full median | Reused median |
|---|---:|---:|---:|---:|
| 001 | 3 | 1 | 29.54 ms | 20.85 ms |
| 002 | 0 | 3 | 40.08 ms | 20.25 ms |
| 003 | 0 | 7 | 44.56 ms | 29.61 ms |
| 004 | 18 | 4 | 55.28 ms | 28.41 ms |
| 005 | 5 | 13 | 50.32 ms | 21.14 ms |
| 006 | 1 | 3 | 40.98 ms | 23.52 ms |
| 007 | 0 | 9 | 119.36 ms | 18.99 ms |
| 008 | 3 | 7 | 42.61 ms | 19.00 ms |
| 009 | 13 | 7 | 45.33 ms | 27.30 ms |

### Summary

- Slingshots detected: 9/9.
- Loaded bird associations: 4/9.
- Preliminary planning readiness: 4/9.
- Total bird detections: 43.
- Total pig detections: 54.
- Full perception median of level medians: 44.56 ms.
- Reused localization median of level medians: 21.14 ms.
- Worst reported full-perception P99: 153.78 ms.
- Median latency ratio: 2.11×.

Bird and pig detection counts include false positives and must not be interpreted as accuracy metrics.

Explicit localization reuse excludes automatic cache validation overhead.

## Automatic caching

Stationary sequence of 120 frames:

| Metric | Result |
|---|---:|
| Cache hits | 116 |
| Cache misses | 4 |
| Cache hit rate | 96.67% |
| Cache validation median | 3.72 ms |
| Full perception median | 48.30 ms |
| Cached session median | 25.58 ms |
| Median speedup | 1.89× |
| Full perception P99 | 71.10 ms |
| Cached session P99 | 50.05 ms |

All nine tested nonzero synthetic image translations invalidated the cache. This does not establish movement rejection accuracy across all gameplay scenes.

## Serialization

Reference observation containing three birds and one pig.

| Metric | Serialization | Deserialization |
|---|---:|---:|
| Median | 37.35 µs | 32.17 µs |
| Mean | 38.79 µs | 34.39 µs |
| P95 | 43.55 µs | 54.07 µs |
| P99 | 71.60 µs | 65.73 µs |

- Iterations: 10,000.
- Schema version: 1.
- Compact JSON size: 1,403 bytes.
- Pretty JSON size: 2,645 bytes.
- Reference round-trip correctness: passed.

## JSONL recording

| Metric | Flush every 1 | Flush every 100 |
|---|---:|---:|
| Observations | 10,000 | 10,000 |
| File size | 14,172,556 bytes | 14,172,556 bytes |
| Write time | 0.4475 s | 0.5526 s |
| Read time | 0.3623 s | 0.5465 s |
| Write throughput | 22,345/s | 18,097/s |
| Read throughput | 27,599/s | 18,297/s |

These measurements use buffered file operations and do not establish durable physical-storage throughput.

The unexpected performance difference between flush intervals requires repeated measurements before drawing conclusions.

## Reproduction

```bash
uv run pytest --cov=yeet --cov-report=term-missing

uv run python benchmarks/adaptive_slingshot_experiment.py --iterations 100

uv run python benchmarks/perception_experiment.py \
    --image data/screenshots/first_frame.png

uv run python benchmarks/slingshot_cache_experiment.py \
    --iterations 120

uv run python benchmarks/serialization_experiment.py \
    --iterations 10000
```

## Limitations

All reported measurements describe the current development environment and workloads.

The benchmark dataset is small and was used during detector development. No independent generalization claim is made.

Live capture, input execution and complete gameplay performance are not included in the perception latency measurements.