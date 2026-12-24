# Metadata Intelligence and Live Neural Perception

**Date:** December 23–24, 2026
**Status:** Development Milestone Complete
**Project:** YEET

## 1. Objectives

- Reduce dependence on unreliable visual inventory detection.
- Analyze locally available level metadata.
- Establish metadata-assisted inventory verification.
- Improve neural detector generalization.
- Combine complementary perception systems.
- Integrate learned detections into the persistent world model.
- Establish continuous GPU-accelerated live inference.

## 2. Level Metadata Analysis

Implemented read-only analysis of locally installed game metadata.

The analysis extracts:

- Object definition identifiers.
- Bird species.
- Pig variants.
- Initial inventory counts.
- Ability variants.
- Position and orientation availability.
- Camera metadata availability.

The analyzer processes supported Lua bytecode instructions
without executing the original game scripts.

Results:

- Candidate level files: 515.
- Successfully parsed files: 515.
- Failed files: 0.
- Object records analyzed: 61,724.
- Complete position and orientation records: 61,724.
- Unique object definitions: 414.

The generated census stores analytical metadata rather than
reconstructed game levels.

## 3. Bird and Pig Coverage

Identified nine playable bird classes and six pig variants.

The census includes 1,870 recognized bird instances and
3,705 recognized pig instances.

Corrected species aliases for white and blue birds.

Identified 19 shockwave ability variants.

ExtraBlueBird and ExtraBoomerangBird remain unresolved
definitions and are excluded from trusted inventory assumptions.

## 4. Metadata-to-Screen Alignment

Implemented uniform-scale coordinate alignment between
metadata observations and gameplay screenshots.

Evaluated six development scenes using visually estimated
pig centers as alignment anchors.

Average per-scene fitted pig RMSE: 0.556 pixels.

The fitted results demonstrate compatibility between the
metadata coordinate system and screenshot coordinates.

These are in-sample alignment residuals, not independent
localization accuracy measurements.

## 5. Loaded Bird Displacement

Identified a systematic discrepancy between initial bird
positions and their observed slingshot positions.

Separated loaded birds from the waiting queue during
metadata alignment evaluation.

Results:

- Average per-frame queue error: 4.876 pixels.
- Loaded species agreement: 6/6.

Exact serialized bird positions cannot be treated as live
bounding-box ground truth.

## 6. Real-Domain Adaptation V2

Extended the previous adaptation pipeline using six
additional gameplay screenshots.

New reference coverage:

- Red: 10.
- Yellow: 5.
- Blue: 11.
- Pig: 18.
- Total: 44.

Retained synthetic replay and previous real training samples.

The adaptation dataset contains 18 unique real images,
including 12 original and six newly added images.

Eight previous development images remain excluded from
adaptation training.

Training completed using CUDA.

## 7. Held-Out Real Gameplay Evaluation

Evaluated Adaptation V1 and Adaptation V2 on six additional
gameplay scenes containing 51 visually estimated entities.

Adaptation V2 improved F1 at IoU 0.50 from 77.08%
to 88.00%.

Blue bird recall improved from 16.67% to 66.67%
at IoU 0.50.

Yellow bird recall improved from 76.92% to 100%.

Median neural inference latency decreased from
129.584 ms to 88.064 ms.

These screenshots were excluded from model adaptation.

## 8. Hybrid Verification Limitations

The existing hybrid verifier demonstrated complementary
strengths and weaknesses.

Hybrid pig detection achieved 100% precision and
92.31% recall at IoU 0.50.

However, contextual verification rejected several valid
learned bird proposals.

Blue bird recall declined to 16.67% in the hybrid pipeline.

This motivated species-routed perception instead of
applying identical verification policies to every entity.

## 9. Species-Routed Perception

Implemented category-specific perception routing.

The current experimental policy selects:

- Learned detections for birds.
- Hybrid detections for pigs.

Results on the routing development set:

- F1 at IoU 0.30: 94.12%.
- F1 at IoU 0.50: 92.16%.
- True positives at IoU 0.50: 47.
- False positives: 4.
- False negatives: 4.

The routing policy was selected using the evaluated scenes.

Consequently, its results require fresh independent
verification before production promotion.

## 10. Metadata Inventory Reconciliation

Implemented metadata-aware reconciliation capable of:

- Comparing observed and expected species counts.
- Reporting missing birds.
- Reporting surplus birds.
- Reporting missing or surplus pigs.
- Quarantining unexpected species.
- Preserving ambiguous observations.

Metadata filtering is conditional on:

- Independently verified level identity.
- Recognized inventory definitions.
- Confirmed initial observation state.

The reconciler never invents missing entity locations.

Initial metadata is not used to overwrite the world
after a shot.

## 11. Level Metadata Catalog

Implemented a reusable catalog containing 515 level entries.

Level identities consist of an episode and an internal
level identifier.

Candidate ranking uses bird and pig count differences.

The catalog preserves tied candidate identities and
does not automatically authorize metadata filtering.

Inventory similarity alone is insufficient to establish
level identity.

## 12. Persistent World Integration

Implemented a routed observation adapter for WorldState.

The adapter preserves:

- Slingshot observations.
- Existing block observations.
- Frame timestamps.
- Frame dimensions.
- Score information.
- Existing world interfaces.

Routed bird and pig detections are converted into
structured entity observations.

Loaded bird identification remains conservative.

Four of six evaluated screenshots successfully
initialized persistent shadow worlds.

Inventory remains provisional when its completeness
cannot be established.

## 13. Persistent CUDA Inference Worker

Implemented a persistent neural inference subprocess.

The worker:

- Loads the model once.
- Retains model parameters in GPU memory.
- Receives screenshot inference requests.
- Returns structured entity detections.
- Operates independently of the core Python environment.

The existing uv environment remains responsible for
capture, classical perception and world tracking.

## 14. Live Shadow Perception

Successfully executed eight consecutive live
perception observations.

Results:

- Captured frames: 8/8.
- CUDA initialization: Successful.
- Median neural request latency: 119.693 ms.
- Median complete pipeline latency: 569.345 ms.
- Persistent world initialized: Yes.

Pig and block proposal counts remained stable.

Loaded bird identification succeeded in two frames.

Autonomous execution remains disabled.

## 15. Regression Verification

Verified the complete regression suite at the end
of the Day 12 world integration milestone.

- Passing tests: 4,855.
- Test runtime: 9.32 seconds.

All supplied Ruff checks passed.

## 16. Implemented Components

### Metadata Analysis

- scripts/inspect_level_metadata.py
- scripts/audit_level_entities.py
- scripts/build_level_census.py
- scripts/match_level_inventory.py
- scripts/calibrate_metadata_alignment.py
- scripts/verify_queue_projection.py

### Real-Domain Adaptation

- scripts/bootstrap_real_annotations.py
- scripts/adapt_center_detector_v2.py

### Perception Integration

- src/yeet/vision/detectors/species_router.py
- src/yeet/vision/detectors/inventory_reconciliation.py
- src/yeet/vision/detectors/metadata_catalog.py
- src/yeet/vision/routed_world.py

### Runtime and Evaluation

- scripts/evaluate_routed_perception.py
- scripts/evaluate_metadata_catalog.py
- scripts/evaluate_routed_world.py
- scripts/learned_perception_worker.py
- scripts/live_routed_shadow.py

## 17. Remaining Limitations

- Loaded bird identification remains unstable.
- Level identity is not automatically verified.
- Inventory counts remain provisional.
- Unknown bird definitions require further investigation.
- Routing has not received fresh independent evaluation.
- Only four entity classes occur in the latest real test set.
- Adaptation V2 synthetic knowledge retention was not re-evaluated.
- Reference bounding boxes are visually estimated.
- Classical perception currently runs twice during live integration.
- Metadata filtering remains disabled for unverified levels.
- Autonomous execution remains disabled.

## 18. Next Development Objectives

Day 13 will focus on:

- Cross-source loaded bird association.
- Ability prediction interfaces.
- Ability-aware trajectory generation.
- Standard bird ability models.
- Collision-aware activation timing.
- Calibration of provisional ability parameters.
- Integration with the shot planner.

Special ability variants will be addressed after the
standard activation pipeline is established.

## 19. Conclusion

Day 12 established a functional connection between
learned visual perception, metadata intelligence and
persistent world tracking.

Species-routed perception achieved substantially better
development-set accuracy than either the original
classical or hybrid pipeline.

Live CUDA inference is operational.

The primary remaining objective is converting reliable
world observations into intelligent ability-aware
gameplay decisions.