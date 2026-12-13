# Computer Vision and World Representation

## Objective

Build a computer vision pipeline that transforms Angry Birds gameplay screenshots into structured observations suitable for future physics simulation, shot planning and machine learning.

## Completed

### Computer vision foundations

- BGR, RGB and HSV color representations.
- HSV-based color segmentation.
- Binary image masks.
- Erosion, dilation, opening and closing.
- Connected component analysis.
- Contour extraction and geometric feature computation.
- Shape-based object scoring.
- Initial pig detection.
- Extensible bird detection framework with an initial Red profile.

### Slingshot localization

Implemented and evaluated multiple approaches:

- Multiscale grayscale template matching.
- Masked normalized cross-correlation.
- Masked mean-centered correlation.
- Binary silhouette IoU matching.
- Spatially restricted search regions.
- Adaptive detection with masked correlation fallback.
- Candidate ambiguity rejection.
- Integral-image-based rectangular foreground counts.

Collected nine normalized gameplay screenshots spanning different backgrounds, bird types, slingshot scales and elevations.

Created a manual annotation utility and evaluated localization against annotated resting bird centers.

The adaptive detector achieved:

- 9/9 localizations within 10 pixels.
- Mean localization error: 4.84 pixels.
- RMSE: 5.11 pixels.
- Maximum error: 8.02 pixels.
- Median level latency: 23.66 ms.
- Eight silhouette detections and one masked fallback.

These results describe the development dataset and do not establish generalization to unseen levels.

### World representation

Implemented immutable models for:

- Points and bounding boxes.
- Frame dimensions.
- Normalized coordinates.
- Slingshot-relative coordinates.
- Bird species and ability profiles.
- Bird, pig, block and slingshot observations.
- Observation coverage.
- Unified world state.

Unknown information is represented explicitly rather than replaced with fabricated values.

Entity identities are currently frame-local.

### Perception pipeline

Integrated bird, pig and slingshot detectors into a unified perception engine.

Implemented:

- Shared HSV preprocessing.
- Detector adapters.
- Loaded bird association.
- Ability overrides.
- Structured world-state generation.
- Explicit slingshot localization reuse.

The perception engine remains independent of the future physics and planning systems.

### Temporal caching

Implemented a stateful perception session with:

- Global frame signatures.
- Local slingshot signatures.
- Normalized mean absolute differences.
- Context-based invalidation.
- Frame dimension validation.
- Periodic revalidation.
- Cache statistics and diagnostic reasons.

Achieved a 96.67% cache hit rate across a stationary 120-frame benchmark.

All nine tested nonzero synthetic translations invalidated cached localization.

### Serialization and recording

Implemented:

- Versioned JSON serialization.
- Typed deserialization.
- Round-trip validation.
- Sequential JSONL recording.
- Append validation.
- Frame and timestamp ordering.
- Lazy observation reading.
- Recording statistics.

A reference observation occupies 1,403 bytes in compact JSON.

## Final engineering results

- Total tests: 808.
- Additional tests compared with the Day 2 starting baseline: 647.
- Overall statement coverage: 88%.
- Full perception median across nine levels: 44.56 ms.
- Perception with explicit localization reuse: 21.14 ms.
- Serialization median: 37.35 microseconds.
- Deserialization median: 32.17 microseconds.

## Known limitations

- Bird detection does not yet reliably support all species.
- Background objects produce false-positive bird and pig detections.
- Terence can be incorrectly classified as Red.
- Material and terrain detection are unimplemented.
- Pig and bird accuracy require formal object-level annotations.
- Game phase and episode rules are supplied externally in current perception benchmarks.
- Physical launch-origin calibration remains unimplemented.
- Cache validation has not been established on diverse live gameplay sequences.
- Slingshot localization requires independent positive and negative validation.
- Planning readiness is a preliminary structural check, not authorization to execute a shot.
- Several existing game-control and stability modules lack test coverage.

## Conclusion

Day 2 establishes Perception V1: a classical computer vision baseline with structured observations, localization caching and dataset recording.

The next major development stage will focus on projectile physics, trajectory measurement and calibration while retaining the current perception system as a measurable baseline.