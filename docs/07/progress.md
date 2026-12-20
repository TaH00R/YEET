
# Hybrid Perception and Learning Infrastructure

**Date:** December 20, 2026  
**Status:** Complete  
**Project:** YEET

## 1. Objectives

- Improve perception reliability across different levels.
- Strengthen autonomous three-star level mastery.
- Improve bird inventory consistency.
- Reduce reliance on hand-engineered recognition rules.
- Establish hybrid classical and learned perception.
- Build automated object detection training infrastructure.
- Preserve existing computer vision and temporal intelligence.

## 2. Autonomous gameplay

Continued development of the autonomous mastery workflow.

The initial legacy-perception session achieved:

- Four victories.
- Four executed shots.
- Zero three-star victories.
- Five attempts.

The session terminated because opening-scene validation
detected a mismatch.

The refined perception session achieved:

- Two victories.
- One three-star victory.
- One mastered level.
- Two initiated levels.
- Three attempts.

The second level exposed additional loaded-bird
recognition failures.

A subsequent session successfully confirmed its initial
five-bird inventory and executed one shot.

However, post-shot inventory reconstruction remained
uncertain.

These experiments demonstrated that ordinary level
victory was achievable, but reliable multi-level
mastery remained unresolved.

## 3. Spatial appearance recovery

Investigated recognition failures caused by inaccurate
candidate localization and partially visible birds.

Implemented and evaluated:

- Spatial appearance search.
- Expanded recognition regions.
- Candidate localization refinement.
- Scale-constrained appearance matching.
- Occlusion-aware sprite recognition.
- Context-sensitive species verification.

Scene-derived entity scale was used to constrain
appearance matching.

One previously unresolved loaded-bird scene was
successfully reconstructed with:

- Five birds.
- Four pigs.
- A verified loaded Red bird.

False Pink detections originating from background
vegetation were suppressed.

All nine bird species remain supported.

## 4. Temporal inventory recovery

Improved inventory reconstruction using temporal
and spatial evidence.

Implemented mechanisms for:

- Retaining previously verified loaded birds.
- Local image-region consistency verification.
- Slingshot-relative observation consistency.
- Queue entity recovery.
- Scene-scaled queue appearance verification.

Initial inventory confirmation improved on the
previously failing observations.

Post-shot inventory and launch lifecycle
reconstruction remain incomplete.

## 5. Architectural transition

Repeated perception failures across new levels
demonstrated the limitations of relying exclusively
on hand-engineered visual recognition.

Adopted a hybrid perception architecture combining:

- Classical computer vision.
- Learned object detection.
- Appearance verification.
- Multi-source perception fusion.
- Temporal entity tracking.
- Persistent world-state reconstruction.

The learned backend will complement rather than
replace the existing perception infrastructure.

Existing components retained include:

- HSV segmentation.
- Template matching.
- Sprite appearance classification.
- Terrain recognition.
- Material recognition.
- Slingshot detection.
- Entity association.
- Kalman filtering.
- Existence estimation.
- Identity resolution.
- Temporal tracking.
- Persistent world models.
- Physics simulation.
- Strategic planning.

## 6. Detection dataset infrastructure

Implemented a reusable detection dataset registry.

Supported capabilities include:

- Stable image identities.
- SHA-256 content hashing.
- Exact image deduplication.
- Level-aware dataset partitioning.
- Training, validation and test assignments.
- Annotation schema validation.
- Bounding-box geometry validation.
- Duplicate annotation detection.
- Dataset leakage prevention for registered levels.

Extended the existing annotation interface to
support slingshot annotations.

The dataset schema supports eleven entity classes,
including nine birds, pigs and slingshots.

## 7. Sprite inventory

Audited the existing sprite registry.

Available assets:

| Entity | Sprites |
|---|---:|
| Red | 7 |
| Yellow | 5 |
| Blue | 4 |
| Black | 7 |
| White | 6 |
| Green | 5 |
| Terence | 3 |
| Orange | 4 |
| Pink | 4 |
| Pig | 54 |
| Total | 99 |

All ten sprite-based entity classes were available.

Initial synthetic generation uses idle, blinking
and flying states.

Unknown, collision and special animation states
were excluded from the initial training dataset.

## 8. Automated background extraction

Implemented automated background extraction from
existing gameplay recordings.

The extraction process uses:

- Restricted spatial regions.
- HSV-based background filtering.
- Candidate region validation.
- Exact-content deduplication.
- Training-level source restrictions.

Extracted:

- 48 sky patches.
- 48 underground background patches.
- 96 total background patches.

No manual background cropping was required.

The initial backgrounds originate from a single
registered level group.

## 9. Synthetic training dataset

Implemented synthetic image-patch generation using
existing sprite references and background patches.

Supported augmentation includes:

- Independent species sampling.
- Random spatial placement.
- Random scaling.
- Random rotation.
- Horizontal background flipping.
- Entity overlap.
- Partial occlusion.
- Negative training samples.
- Deterministic random seeds.

Sprite scales range from 0.30 to 0.75.

Rotation ranges from -35 to +35 degrees.

Automatic annotations are reconstructed from visible
entity ownership masks.

Placements are rejected when an existing entity's
visibility would fall below 45 percent.

Generated two datasets:

- Pilot dataset: 1,000 images.
- Initial training dataset: 10,000 images.

The larger dataset contains 49,112 entity annotations.

## 10. Dataset validation and export

Implemented automatic validation and export of
synthetic detection datasets.

Validation checks include:

- Image dimensions.
- Class ordering.
- Bounding-box validity.
- Annotation consistency.
- Visibility constraints.
- Image identity.
- Duplicate samples.
- Conflicting annotations.
- Class coverage.

The initial training dataset was reduced from
10,000 to 9,139 unique images after deduplication.

All 49,112 entity annotations were retained.

No conflicting annotations were found.

Exported normalized bounding-box annotations
using YOLO-compatible coordinates.

The export currently contains training data only.

Independent validation and test datasets remain
to be prepared.

## 11. Classical perception teacher

Reused the existing production perception engine
as an automatic pseudo-labelling teacher.

Each recorded frame is evaluated using:

- The original image.
- A photometrically perturbed image.

Entity predictions are compared using:

- Species agreement.
- Context agreement.
- Bounding-box intersection over union.
- Appearance confidence.
- Classification margin.

Processed 157 unique gameplay frames.

Produced:

- 586 stable pseudo-labels.
- 291 uncertain predictions.
- 4,915 rejected candidates.

Stable predictions covered Red birds, pigs and
slingshots.

All processed frames contained a stable slingshot
prediction under the agreement policy.

Pseudo-labels remain provisional and are not
considered independently verified ground truth.

## 12. Hard-example mining

Implemented automatic extraction and deduplication
of real-image entity proposals.

Extracted 5,792 original candidate regions.

After deduplication and filtering, retained
977 unique image patches.

The resulting pools contain:

- 244 provisional positives.
- 641 rejected candidates.
- 91 uncertain candidates.
- 1 mixed-evidence candidate.

Rejected candidates are not automatically assigned
negative training labels.

This prevents missed or occluded entities from
being incorrectly taught as background.

Source provenance and split assignments are
retained for every candidate.

## 13. Verification

Added 105 synthetic generation regression tests.

Test coverage includes:

- Bounding-box reconstruction.
- Visibility estimation.
- Occlusion rejection.
- Deterministic transformations.
- Deterministic patch generation.
- Randomized annotation geometry.

Final verification:

- Ruff checks passed.
- Formatting checks completed.
- 4,821 tests passed.
- Zero reported test failures.

## 14. Remaining limitations

- Multi-level autonomous mastery remains incomplete.
- Post-shot inventory reconstruction remains unresolved.
- The learned detector has not yet been trained.
- Real-image species coverage is currently limited.
- Synthetic backgrounds originate from one level group.
- Only 15 mined patches have explicit training assignments.
- 962 mined patches remain unassigned.
- Independent real-image evaluation is not ready.
- Pseudo-labelled observations are not ground truth.

## 15. Next steps

Day 10 will focus on neural object detection.

Planned work:

- Configure the machine learning runtime.
- Select a lightweight detection architecture.
- Train an initial ten-class object detector.
- Evaluate synthetic-data convergence.
- Assess performance on real gameplay recordings.
- Establish independent real-image evaluation.
- Compare learned and classical perception.
- Prepare domain adaptation.

The existing classical slingshot detector will
remain responsible for slingshot localization
during initial learned detector development.
