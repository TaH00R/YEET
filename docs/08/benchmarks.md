# Benchmark Results

**Date:** December 20–21, 2026

## 1. Environment

| Component | Configuration |
|---|---|
| CPU | Intel Core i5-13420H |
| Operating system | Linux / CachyOS |
| Desktop compositor | Hyprland |
| Python | 3.12.16 |
| Environment manager | uv |
| ML framework | PyTorch 2.16.0+cu132 |
| GPU acceleration | CUDA |
| Computer vision | NumPy / OpenCV |
| Game runtime | Wine |
| Inference resolutions | 1840x1053, 1920x1080 |

GPU model and peak VRAM consumption
were not recorded.

## 2. Synthetic Dataset

| Metric | Pilot | Full V1 |
|---|---:|---:|
| Generated images | 1000 | 10000 |
| Unique images | 977 | 9139 |
| Removed duplicates | 23 | 861 |
| Conflicting annotations | 0 | 0 |
| Unique negative images | 73 | 190 |
| Entity annotations | 4983 | 49112 |
| Occluded entities | 847 | 8552 |
| Generation time | 3.905 s | 43.607 s |
| Generation throughput | 256.07/s | 229.32/s |

The final training evaluation excluded exact
cross-dataset duplicates.

## 3. Architecture Verification

| Metric | Result |
|---|---:|
| Trainable parameters | 197494 |
| FP32 parameter size | 0.753 MiB |
| Input tensor | 2 x 3 x 384 x 384 |
| Classification tensor | 2 x 10 x 96 x 96 |
| Geometry tensor | 2 x 4 x 96 x 96 |
| Gradient tensors | 118 |
| Initial gradient norm | 215.980817 |
| Finite gradients | True |
| Parameter optimization | PASS |

All architecture smoke checks passed.

## 4. Smoke Training

Configuration:

- Training images: 1024
- Validation images: 256
- Batch size: 8
- Learning rate: 0.0003
- Epochs: 2

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 23.304795 | 11.023014 |
| 2 | 7.322576 | 5.812643 |

Total training time: 11.577 seconds.

## 5. Full Synthetic Training

| Property | Value |
|---|---:|
| Training images | 9139 |
| Validation images | 904 |
| Batch size | 8 |
| Learning rate | 0.0003 |
| Epochs | 8 |
| Training time | 338.364 s |
| Final training loss | 0.345590 |
| Final validation loss | 0.390897 |
| Validation classification loss | 0.351425 |
| Validation localization loss | 0.019736 |

## 6. Synthetic Detection Evaluation

| Metric | Smoke | Full V1 | Adapted V1 |
|---|---:|---:|---:|
| AP50 | 0.200942 | 0.945040 | 0.945021 |
| AP75 | 0.010070 | 0.559220 | 0.539483 |
| mAP50-95 | 0.052146 | 0.540672 | 0.536123 |

Evaluation images: 904.

Reference annotations: 4983.

The synthetic evaluation domain was used
during model development and is not an
independent real-world test.

## 7. Adapted Per-Class Synthetic Performance

| Class | Targets | AP50 | AP75 | AP50-95 |
|---|---:|---:|---:|---:|
| Red | 487 | 0.9382 | 0.6230 | 0.5570 |
| Yellow | 541 | 0.9374 | 0.5131 | 0.5232 |
| Blue | 531 | 0.8700 | 0.3184 | 0.4148 |
| Black | 492 | 0.9663 | 0.5851 | 0.5604 |
| White | 495 | 0.9753 | 0.7335 | 0.6416 |
| Green | 497 | 0.9549 | 0.6045 | 0.5665 |
| Terence | 488 | 0.9654 | 0.6921 | 0.6251 |
| Orange | 483 | 0.9403 | 0.4025 | 0.4656 |
| Pink | 483 | 0.9557 | 0.4424 | 0.4996 |
| Pig | 486 | 0.9466 | 0.4804 | 0.5075 |

## 8. Adapted Confidence Sweep

| Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0.05 | 0.2603 | 0.9585 | 0.4094 |
| 0.10 | 0.4995 | 0.9561 | 0.6562 |
| 0.20 | 0.8236 | 0.9490 | 0.8819 |
| 0.30 | 0.9377 | 0.9388 | 0.9382 |
| 0.50 | 0.9865 | 0.8358 | 0.9049 |
| 0.70 | 0.9963 | 0.3797 | 0.5498 |

Threshold 0.30 provided the strongest F1
among the evaluated operating points.

It remains a development operating point,
not an independently calibrated threshold.

## 9. Real-Domain Adaptation Configuration

| Property | Value |
|---|---:|
| Real adaptation frames | 12 |
| Reserved development frames | 8 |
| Synthetic samples per epoch | 2048 |
| Real samples per epoch | 768 |
| Total samples per epoch | 2816 |
| Epochs | 4 |
| Total sample presentations | 11264 |
| Learning rate | 0.00005 |
| Batch size | 8 |

Sample counts include repeated and newly
cropped observations.

They do not represent unique labeled images.

## 10. Adaptation Training Loss

| Epoch | Total | Classification | Localization |
|---|---:|---:|---:|
| 1 | 0.381012 | 0.339533 | 0.020739 |
| 2 | 0.350403 | 0.309889 | 0.020257 |
| 3 | 0.339700 | 0.299751 | 0.019975 |
| 4 | 0.337438 | 0.297780 | 0.019829 |

Total loss reduction: approximately 11.44%.

The combined adaptation and synthetic evaluation
command completed in approximately 53 seconds.

## 11. Synthetic Knowledge Retention

| Metric | Full V1 | Adapted V1 | Change |
|---|---:|---:|---:|
| AP50 | 94.5040% | 94.5021% | -0.0019 pp |
| AP75 | 55.9220% | 53.9483% | -1.9737 pp |
| mAP50-95 | 54.0672% | 53.6123% | -0.4549 pp |
| Precision at 0.30 | 92.95% | 93.77% | +0.82 pp |
| Recall at 0.30 | 93.60% | 93.88% | +0.28 pp |
| F1 at 0.30 | 93.27% | 93.82% | +0.55 pp |

The model retained nearly all synthetic
AP50 performance after real-domain adaptation.

## 12. Real-Gameplay Class Distribution

| Class | Original | Adapted | Reference |
|---|---:|---:|---:|
| Red | 61 | 74 | 74 |
| Pig | 67 | 37 | 37 |
| Blue | 58 | 8 | 0 |
| Terence | 56 | 8 | 0 |
| Orange | 11 | 0 | 0 |
| Pink | 8 | 0 | 0 |
| Total | 261 | 127 | 111 |

Incorrect species proposals:

- Original: 133
- Adapted: 16
- Reduction: 87.97%

Total detections decreased by 51.34%.

Reference counts were obtained through
visual inspection.

## 13. Teacher Agreement

| Metric | Original | Adapted |
|---|---:|---:|
| Compared frames | 18 | 18 |
| Teacher entities | 57 | 57 |
| Learned entities | 225 | 111 |
| Agreements | 52 | 57 |
| Teacher-only entities | 5 | 0 |
| Learned-only entities | 173 | 54 |
| Teacher coverage | 91.23% | 100% |

Teacher agreement is not equivalent to
independent detection accuracy.

## 14. Hybrid Shadow Evaluation

| Metric | Original Hybrid | Adapted Hybrid |
|---|---:|---:|
| Frames | 20 | 20 |
| Classical detections | 101 | 101 |
| Learned detections | 261 | 127 |
| Agreements | 88 | 101 |
| Classification conflicts | 6 | 0 |
| Novel proposals | 167 | 26 |
| Accepted additions | 2 | 10 |
| Final hybrid detections | 103 | 111 |
| Classical detections preserved | 100% | 100% |

Accepted additional detections increased
from two to ten.

Remaining novel false-positive proposals
were rejected by the adapted hybrid.

## 15. Adapted Hybrid Rejection Reasons

| Reason | Count |
|---|---:|
| Queue species conflict | 8 |
| Loaded species conflict | 8 |
| Total | 16 |

## 16. Real-Development Evaluation at IoU 0.30

### Combined Dataset

| Model | Precision | Recall | F1 | Mean IoU |
|---|---:|---:|---:|---:|
| Original | 0.3755 | 0.8829 | 0.5269 | 0.7095 |
| Adapted | 0.8740 | 1.0000 | 0.9328 | 0.7784 |
| Classical | 1.0000 | 0.9099 | 0.9528 | 0.8290 |
| Hybrid | 1.0000 | 1.0000 | 1.0000 | 0.8321 |

| Model | TP | FP | FN |
|---|---:|---:|---:|
| Original | 98 | 163 | 13 |
| Adapted | 111 | 16 | 0 |
| Classical | 101 | 0 | 10 |
| Hybrid | 111 | 0 | 0 |

## 17. Real-Development Evaluation at IoU 0.50

### Combined Dataset

| Model | Precision | Recall | F1 | Mean IoU |
|---|---:|---:|---:|---:|
| Original | 0.3678 | 0.8649 | 0.5161 | 0.7146 |
| Adapted | 0.8740 | 1.0000 | 0.9328 | 0.7784 |
| Classical | 1.0000 | 0.9099 | 0.9528 | 0.8290 |
| Hybrid | 1.0000 | 1.0000 | 1.0000 | 0.8321 |

| Model | TP | FP | FN |
|---|---:|---:|---:|
| Original | 96 | 165 | 15 |
| Adapted | 111 | 16 | 0 |
| Classical | 101 | 0 | 10 |
| Hybrid | 111 | 0 | 0 |

## 18. Adaptation Replay Results at IoU 0.50

Frames: 12.

Reference entities: 63.

| Model | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.4118 | 0.7778 | 0.5385 | 49 | 70 | 14 |
| Adapted | 1.0000 | 1.0000 | 1.0000 | 63 | 0 | 0 |
| Classical | 1.0000 | 1.0000 | 1.0000 | 63 | 0 | 0 |
| Hybrid | 1.0000 | 1.0000 | 1.0000 | 63 | 0 | 0 |

These frames participated in adaptation
and must not be treated as independent evaluation.

## 19. Reserved Development Results at IoU 0.50

Frames: 8.

Reference entities: 48.

| Model | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.3310 | 0.9792 | 0.4947 | 47 | 95 | 1 |
| Adapted | 0.7500 | 1.0000 | 0.8571 | 48 | 16 | 0 |
| Classical | 1.0000 | 0.7917 | 0.8837 | 38 | 0 | 10 |
| Hybrid | 1.0000 | 1.0000 | 1.0000 | 48 | 0 | 0 |

| Model | Mean Matched IoU |
|---|---:|
| Original | 0.6822 |
| Adapted | 0.7792 |
| Classical | 0.8435 |
| Hybrid | 0.8475 |

Classical recall increased from 79.17%
to 100% through hybrid recovery.

All ten missed reference entities
were recovered without false positives.

The reserved scene was excluded from
adaptation training but was previously
inspected during development.

## 20. Synthetic Inference Performance

| Model | Throughput | Amortized Latency |
|---|---:|---:|
| Smoke | 499.72 images/s | 2.001 ms |
| Full V1 | 346.46 images/s | 2.886 ms |
| Adapted V1 | 504.02 images/s | 1.984 ms |

These are batched synthetic inference
measurements.

They are not full-resolution gameplay
or end-to-end perception latency measurements.

The measured throughput difference does
not establish an architectural speedup,
as the model architecture is unchanged.

## 21. Full-Resolution Learned Inference

| Metric | Original | Adapted |
|---|---:|---:|
| Frames | 20 | 20 |
| Tiles per frame | 28 | 28 |
| Confidence threshold | 0.30 | 0.30 |
| Overlap | 96 px | 96 px |
| Median latency | 76.535 ms | 113.111 ms |
| P95 latency | 126.972 ms | 140.490 ms |
| Mean latency | 113.826 ms | 122.239 ms |
| First-frame latency | 813.43 ms | 386.63 ms |

Measured median full-frame latency
increased by approximately 47.79%.

Repeated controlled benchmarking is
required to determine the cause.

## 22. Regression Verification

| Check | Result |
|---|---|
| Ruff linting | PASS |
| Ruff formatting | PASS |
| Architecture verification | PASS |
| Target encoding | PASS |
| Forward propagation | PASS |
| Loss computation | PASS |
| Backpropagation | PASS |
| Parameter optimization | PASS |
| Synthetic training | PASS |
| Real-domain adaptation | PASS |
| Tiled inference | PASS |
| Hybrid shadow evaluation | PASS |
| Real-development evaluation | PASS |
| Final regression suite | PASS |

Previous confirmed full-suite count:
4821 passing tests.

The final suite was reported to pass,
but its exact test count was not supplied.

## 23. Checkpoints

| Checkpoint | Purpose |
|---|---|
| day10_smoke/best.pt | Initial training verification |
| day10_full_v1/best.pt | Full synthetic training |
| day10_adapted_v1/adapted.pt | Real-domain adaptation |

Checkpoint directory:

models/center_detector/

## 24. Acceptance Criteria

| Criterion | Target | Result |
|---|---:|---:|
| Synthetic AP50 | >= 90% | 94.50% |
| Synthetic mAP50-95 | >= 50% | 53.61% |
| Classical detection preservation | 100% | 100% |
| Combined hybrid precision | 100% | 100% |
| Combined hybrid recall | 100% | 100% |
| Recovered classical misses | 10 | 10 |
| Full-frame median inference | < 100 ms | 113.111 ms |

All listed development accuracy targets passed.

The inference latency target remains unmet.

## 25. Evaluation Limitations

- Real annotations are visually estimated.
- Only 20 real frames were evaluated.
- Observations represent three distinct layouts.
- Twelve frames participated in adaptation.
- Reserved development frames are not an
  independently collected unseen-level dataset.
- All real reference birds are Red.
- GPU memory consumption was not measured.
- Live hybrid execution was not tested.

## 26. Final Status

| Component | Status |
|---|---|
| Neural detection architecture | COMPLETE |
| GPU training pipeline | COMPLETE |
| Synthetic evaluation | COMPLETE |
| Real-domain adaptation | COMPLETE |
| Hybrid shadow evaluation | COMPLETE |
| Regression verification | COMPLETE |
| Runtime latency optimization | PENDING |
| Independent real evaluation | PENDING |
| Live hybrid integration | PENDING |
| Autonomous mastery verification | PENDING |

Day 10 development milestone: COMPLETE.

Production promotion: NOT AUTHORIZED.