# Benchmark Results

**Date:** December 23–24, 2026

## 1. Environment

| Component | Configuration |
|---|---|
| CPU | Intel Core i5-13420H |
| GPU | NVIDIA RTX 4050 Laptop GPU |
| Operating system | CachyOS Linux |
| Desktop compositor | Hyprland |
| Python | 3.12.16 |
| Environment manager | uv |
| PyTorch | 2.16.0+cu132 |
| GPU acceleration | CUDA |
| Game runtime | Wine |
| Screenshot resolution | 1840x1053 |

Peak GPU memory consumption was not recorded.

## 2. Metadata Census

| Metric | Result |
|---|---:|
| Candidate files | 515 |
| Parsed files | 515 |
| Failed files | 0 |
| Total object records | 61,724 |
| Complete geometry records | 61,724 |
| Unique definitions | 414 |
| Recognized bird instances | 1,870 |
| Recognized pig instances | 3,705 |
| Shockwave variants | 19 |
| Workers | 4 |
| Census runtime | 1.280 s |

## 3. Bird Coverage

| Species | Instances |
|---|---:|
| Yellow | 543 |
| Red | 318 |
| White | 260 |
| Black | 203 |
| Blue | 192 |
| Terence | 169 |
| Green | 108 |
| Pink | 41 |
| Orange | 36 |
| Total | 1,870 |

## 4. Pig Coverage

| Variant | Instances |
|---|---:|
| Small | 1,790 |
| Medium | 1,105 |
| Helmet | 342 |
| Large | 289 |
| Grandpa | 155 |
| King | 24 |
| Total | 3,705 |

## 5. Unknown Bird Definitions

| Definition | Instances |
|---|---:|
| ExtraBlueBird | 4 |
| ExtraBoomerangBird | 2 |

These definitions remain unresolved.

## 6. Metadata Alignment

| Scene | Fitted Scale | Pig RMSE (px) |
|---|---:|---:|
| Level 07 | 11.146866 | 0.232 |
| Level 08 | 10.534324 | 0.388 |
| Level 09 | 10.077753 | 0.424 |
| Level 10 | 9.798932 | 0.445 |
| Level 11 | 10.464315 | 1.416 |
| Level 12 | 9.984270 | 0.429 |

Average per-scene fitted RMSE: 0.556 px.

These positions participated in alignment fitting.

## 7. Queue Projection

| Scene | Matched Queue Birds | Mean Error | Maximum Error |
|---|---:|---:|---:|
| Level 07 | 4 | 6.292 | 14.544 |
| Level 08 | 3 | 2.115 | 2.401 |
| Level 09 | 3 | 3.304 | 5.058 |
| Level 10 | 4 | 1.744 | 2.787 |
| Level 11 | 3 | 2.838 | 4.237 |
| Level 12 | 3 | 12.964 | 14.398 |

All positional errors are expressed in pixels.

Average per-frame mean error: 4.876 px.

Loaded bird species agreement: 6/6.

## 8. Adaptation V2 Configuration

| Parameter | Value |
|---|---:|
| Original real training frames | 12 |
| New real training frames | 6 |
| Reserved development frames | 8 |
| New real annotations | 44 |
| Synthetic samples per epoch | 1,024 |
| Real crops per epoch | 512 |
| Total samples per epoch | 1,536 |
| Batch size | 8 |
| Epochs | 4 |
| Learning rate | 0.00003 |
| Total optimizer steps | 768 |
| Total processed samples | 6,144 |
| Measured epoch runtime | 20.39 s |

## 9. Adaptation Training Results

| Epoch | Total Loss | Classification | Localization | Runtime |
|---|---:|---:|---:|---:|
| 1 | 0.401100 | 0.360135 | 0.020482 | 5.50 s |
| 2 | 0.366421 | 0.327100 | 0.019661 | 4.66 s |
| 3 | 0.360419 | 0.320980 | 0.019719 | 5.37 s |
| 4 | 0.356223 | 0.316856 | 0.019684 | 4.86 s |

Training loss reduction: 11.19%.

Training loss does not independently establish generalization.

## 10. Held-Out Real Dataset Coverage

| Class | Reference Entities |
|---|---:|
| Red | 6 |
| Blue | 6 |
| Yellow | 13 |
| Pig | 26 |
| Total | 51 |

Dataset contains six distinct captured scenes.

No frames from this dataset participated in adaptation.

## 11. Detection Performance at IoU 0.30

| Pipeline | Precision | Recall | F1 |
|---|---:|---:|---:|
| Classical | 0.9375 | 0.5882 | 0.7229 |
| Adapted V1 | 0.8667 | 0.7647 | 0.8125 |
| Adapted V2 | 0.9184 | 0.8824 | 0.9000 |
| Hybrid | 0.9535 | 0.8039 | 0.8723 |
| Routed V1 | 0.9412 | 0.9412 | 0.9412 |

## 12. Detection Performance at IoU 0.50

| Pipeline | Precision | Recall | F1 | Mean Matched IoU |
|---|---:|---:|---:|---:|
| Classical | 0.9062 | 0.5686 | 0.6988 | 0.8238 |
| Adapted V1 | 0.8222 | 0.7255 | 0.7708 | 0.7406 |
| Adapted V2 | 0.8980 | 0.8627 | 0.8800 | 0.7399 |
| Hybrid | 0.9302 | 0.7843 | 0.8511 | 0.8089 |
| Routed V1 | 0.9216 | 0.9216 | 0.9216 | 0.7758 |

## 13. Detection Confusion Counts at IoU 0.50

| Pipeline | TP | FP | FN |
|---|---:|---:|---:|
| Classical | 29 | 3 | 22 |
| Adapted V1 | 37 | 8 | 14 |
| Adapted V2 | 44 | 5 | 7 |
| Hybrid | 40 | 3 | 11 |
| Routed V1 | 47 | 4 | 4 |

## 14. Routed Per-Class Performance

IoU threshold: 0.50.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Red | 1.0000 | 1.0000 | 1.0000 |
| Yellow | 1.0000 | 1.0000 | 1.0000 |
| Blue | 0.6667 | 0.6667 | 0.6667 |
| Pig | 1.0000 | 0.9231 | 0.9600 |

Two false orange proposals were produced.

Other bird species have no positive reference instances
in this dataset.

## 15. Neural Inference Performance

| Metric | Adapted V1 | Adapted V2 |
|---|---:|---:|
| Median | 129.584 ms | 88.064 ms |
| P95 | 407.516 ms | 312.916 ms |
| Mean | 178.974 ms | 137.944 ms |

Median latency reduction: 32.04%.

Only six images were measured.

Cold-start overhead is included.

## 16. Routed World Integration

| Metric | Result |
|---|---:|
| Evaluated screenshots | 6 |
| Classical bird proposals | 14 |
| Routed bird proposals | 27 |
| Classical pig proposals | 18 |
| Routed pig proposals | 24 |
| Correct loaded species identified | 4 |
| Persistent shadow worlds initialized | 4 |
| Autonomous executions | 0 |

## 17. Live CUDA Inference

| Frame | Neural Request | Complete Pipeline |
|---|---:|---:|
| 1 | 933.60 ms | 1,955.00 ms |
| 2 | 280.39 ms | 719.73 ms |
| 3 | 123.55 ms | 374.90 ms |
| 4 | 97.28 ms | 643.93 ms |
| 5 | 115.84 ms | 458.57 ms |
| 6 | 257.46 ms | 640.06 ms |
| 7 | 101.51 ms | 296.57 ms |
| 8 | 81.88 ms | 498.63 ms |

### Summary

| Metric | Result |
|---|---:|
| Captured frames | 8 |
| Neural request median | 119.693 ms |
| Complete pipeline median | 569.345 ms |
| Stable pig proposal count | 3 |
| Stable block proposal count | 49 |
| Bird proposal range | 5–8 |
| Loaded bird identified | 2/8 |
| Persistent world initialized | Yes |

Neural request latency includes interprocess communication.

Complete pipeline latency includes capture, inference,
verification and world integration.

The current implementation repeats classical perception.

## 18. Regression Verification

| Milestone | Passing Tests |
|---|---:|
| Species routing | 4,836 |
| Inventory reconciliation | 4,843 |
| Metadata catalog | 4,849 |
| Routed world integration | 4,855 |

Final Day 12 measured regression runtime: 9.32 seconds.

## 19. Benchmark Limitations

- Real reference bounding boxes are approximate.
- The routing policy was selected on the evaluated data.
- A fresh independent routing test is required.
- Six-image latency measurements have limited statistical power.
- Camera alignment residuals are fitted measurements.
- No autonomous gameplay accuracy has been established.
- Ability-aware prediction has not yet been benchmarked.