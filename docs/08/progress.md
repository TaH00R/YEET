# Learned Detection and Hybrid Perception

**Date:** December 20–21, 2026
**Status:** Complete
**Project:** YEET

## 1. Objectives

- Develop a lightweight neural object detector.
- Introduce GPU-accelerated model training.
- Train on the previously generated synthetic dataset.
- Evaluate detection accuracy and localization quality.
- Support inference on full-resolution gameplay captures.
- Reduce the synthetic-to-real domain gap.
- Combine learned detection with classical computer vision.
- Recover missed entities without introducing false positives.
- Preserve existing perception and gameplay functionality.

## 2. Neural Network Architecture

Implemented CenterDetector, a lightweight anchor-free
convolutional object detector.

The architecture consists of:

- Pretrained MobileNetV3 Small backbone.
- Multi-scale feature extraction.
- Feature projection and fusion.
- Depthwise separable convolutions.
- Class-specific center heatmaps.
- Shared bounding-box regression.
- Center offset and logarithmic size prediction.

Architecture specifications:

| Property | Value |
|---|---:|
| Input resolution | 384 x 384 |
| Output stride | 4 |
| Heatmap resolution | 96 x 96 |
| Detection classes | 10 |
| Regression channels | 4 |
| Trainable parameters | 197,494 |
| FP32 parameter size | 0.753 MiB |

The detector supports nine bird species and pigs.

Slingshot recognition remains the responsibility of
the classical perception pipeline.

The existing NumPy neural network framework remains
available independently of the PyTorch detector.

## 3. Machine Learning Environment

Established a separate machine learning environment
under data/ml-env.

The environment provides:

- PyTorch
- Torchvision
- CUDA acceleration
- GPU-based tensor computation
- Automatic differentiation

PyTorch remains independent of the core YEET environment.

This separation avoids introducing unnecessary machine
learning dependencies into existing CPU-based components.

## 4. Target Encoding

Implemented dense center-based detection targets.

Each object is represented using:

- A class-specific Gaussian heatmap.
- Horizontal and vertical center offsets.
- Logarithmic bounding-box width and height.
- A positive-center regression mask.

Implemented same-cell collision handling to avoid
incompatible geometry targets at a shared center location.

## 5. Detection Loss

Implemented a combined training objective consisting of:

- Modified focal heatmap loss.
- Masked Smooth L1 localization loss.

Training uses AdamW optimization and gradient clipping.

Verified:

- Forward propagation.
- Target encoding.
- Classification output dimensions.
- Geometry output dimensions.
- Loss computation.
- Backpropagation.
- Finite gradients.
- Parameter updates.

## 6. Synthetic Training

Trained the detector using the synthetic dataset
established during Day 9.

Training configuration:

- 9,139 unique training images.
- 904 synthetic validation images.
- Batch size of 8.
- Learning rate of 0.0003.
- Eight full training epochs.

The original full-training checkpoint achieved:

- AP50: 0.945040
- AP75: 0.559220
- mAP50-95: 0.540672

These results established that the detector successfully
learned synthetic object appearance and localization.

The evaluation dataset shares the synthetic generation
domain used during training and model development.

## 7. Detection Decoding

Implemented a complete inference decoding pipeline:

- Sigmoid probability conversion.
- Local maximum extraction.
- Top-K candidate selection.
- Center offset reconstruction.
- Bounding-box size reconstruction.
- Image-boundary clipping.
- Class-aware non-maximum suppression.

The decoder converts dense network outputs into
structured entity detections.

## 8. Full-Resolution Tiled Inference

Implemented overlapping tiled inference to preserve
small-object detail in gameplay screenshots.

Supported evaluation resolutions:

- 1840 x 1053
- 1920 x 1080

Inference configuration:

- Tile size: 384 x 384
- Overlap: 96 pixels
- Tiles per evaluated frame: 28
- Batched GPU inference
- Tile ownership regions
- Global prediction reconciliation

This avoids excessive downscaling of small birds
and pigs in full-resolution observations.

## 9. Initial Real-Gameplay Evaluation

The original synthetic model was evaluated on
20 real gameplay captures.

Results:

- Learned detections: 261
- Classical detections: 101
- Visually estimated reference entities: 111
- Incorrect species proposals: 133

Although synthetic performance was strong, real
gameplay produced substantial false-positive noise.

The primary suspected cause was the visual domain
gap between synthetic training patches and real scenes.

Real gameplay includes more complex vegetation,
terrain, structures, interfaces and occlusion.

## 10. Initial Hybrid Shadow Evaluation

Implemented a shadow-mode hybrid evaluation pipeline.

The classical perception system remains responsible
for established entity recognition.

The neural network supplies additional proposals.

Proposals are partitioned into:

- Agreements with classical detections.
- Classification conflicts.
- Novel entity proposals.

Novel proposals undergo contextual verification
and duplicate suppression.

Initial hybrid results:

- Classical detections: 101
- Neural detections: 261
- Agreements: 88
- Conflicts: 6
- Novel proposals: 167
- Accepted additional entities: 2
- Final hybrid detections: 103

The initial experiment demonstrated that learned
proposals could recover some classical detection misses.

## 11. Real-Domain Adaptation

Implemented fine-tuning using a combination of
synthetic replay and real gameplay crops.

Approximate reference annotations were obtained
through visual inspection of gameplay screenshots.

Dataset partition:

- 12 adaptation frames.
- 8 reserved development frames.
- Three distinct scene layouts.

The reserved layout was excluded from adaptation
training.

Training configuration:

| Property | Value |
|---|---:|
| Synthetic samples per epoch | 2048 |
| Real samples per epoch | 768 |
| Total samples per epoch | 2816 |
| Synthetic replay ratio | 72.73% |
| Real adaptation ratio | 27.27% |
| Learning rate | 0.00005 |
| Batch size | 8 |
| Adaptation epochs | 4 |

Hard-example sampling prioritizes regions responsible
for previously incorrect neural proposals.

Synthetic replay preserves appearance knowledge
for species not represented in the real adaptation frames.

## 12. Knowledge Retention

After adaptation, synthetic performance remained
close to the original full-training checkpoint.

| Metric | Before | After |
|---|---:|---:|
| AP50 | 0.945040 | 0.945021 |
| AP75 | 0.559220 | 0.539483 |
| mAP50-95 | 0.540672 | 0.536123 |

Real-domain adaptation reduced incorrect species
proposals from 133 to 16.

This demonstrates substantial domain adaptation
with limited degradation of synthetic performance.

Localization quality at stricter synthetic IoU
thresholds decreased slightly.

## 13. Adapted Hybrid Perception

Repeated hybrid evaluation using the adapted model.

Results:

- Classical detections: 101
- Learned detections: 127
- Agreements: 101
- Classification conflicts: 0
- Novel proposals: 26
- Accepted additional entities: 10
- Rejected novel proposals: 16
- Final hybrid detections: 111

All classical detections were preserved.

All ten classical detection misses were recovered.

All sixteen remaining false-positive proposals
were rejected by contextual verification.

## 14. Localization-Aware Evaluation

Implemented a real-development evaluation script using
class-consistent bounding-box matching.

The evaluation measures:

- Precision
- Recall
- F1 score
- Mean matched IoU
- True positives
- False positives
- False negatives

At IoU 0.50:

- Precision: 1.0000
- Recall: 1.0000
- F1: 1.0000
- Mean IoU: 0.8321
- True positives: 111
- False positives: 0
- False negatives: 0

On the reserved development layout, all 48
reference entities were correctly matched.

## 15. Regression Verification

Resolved pytest collection problems caused by:

- Executable ML evaluation scripts being collected
  as unit tests.
- Missing repository-root imports.

Configured test discovery to target the tests directory.

The final regression suite passed successfully.

The exact final passing-test count was not recorded
in the supplied terminal output.

## 16. Implemented Components

### Core ML Modules

- src/yeet/ml/center_detector.py
- src/yeet/ml/detection_data.py
- src/yeet/ml/detection_decoder.py
- src/yeet/ml/tiled_detector.py

### Training and Evaluation

- scripts/train_center_detector.py
- scripts/evaluate_center_detector.py
- scripts/test_learned_perception.py
- scripts/evaluate_hybrid_proposals.py
- scripts/adapt_center_detector.py
- scripts/evaluate_real_detection.py

## 17. Remaining Limitations

- Real reference annotations are visually estimated.
- Only three real scene layouts were evaluated.
- Real adaptation primarily contains Red birds and pigs.
- Twelve evaluated frames participated in adaptation.
- Reserved development frames are not an independent
  unseen-level test dataset.
- Neural inference increased measured full-frame latency.
- Live hybrid execution remains disabled.
- Learned perception is not yet integrated with
  the production temporal tracking pipeline.

## 18. Next Development Objectives

Day 11 will focus on production integration:

- Independent evaluation on unseen levels.
- Persistent model loading.
- Runtime inference integration.
- Hybrid verification optimization.
- Temporal entity reconciliation.
- Loaded bird and inventory reliability.
- Controlled autonomous gameplay verification.

The original from-scratch neural network framework
is retained for future learned shot evaluation and
experience-driven strategic planning.

## 19. Conclusion

Day 10 established a complete learned detection
pipeline, from target encoding and GPU training
to real-domain adaptation and hybrid verification.

The classical and learned perception systems
demonstrated complementary strengths.

The hybrid system achieved perfect detection matching
on the current real-development benchmark while
preserving all established classical detections.

Independent generalization and live autonomous
execution remain future development objectives.