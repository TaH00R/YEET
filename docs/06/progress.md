
# Robust Perception and Autonomous Level Mastery

**Date:** December 19, 2026
**Status:** In progress
**Project:** YEET

## 1. Objectives

- Improve bird and pig recognition across different levels.
- Resolve grass occlusion and small-pig detection failures.
- Develop active perception using native camera controls.
- Preserve reliable bird inventory across consecutive shots.
- Improve terminal-state, star, and score recognition.
- Implement autonomous retries and three-star level mastery.
- Optimize perception without sacrificing recognition accuracy.

## 2. Universal bird recognition

Expanded the perception system to recognize nine bird species:

- Red
- Yellow
- Blue
- Black
- White
- Green
- Terence
- Orange
- Pink

Introduced sprite-based appearance classification using locally
available game assets as recognition references.

The recognition database contains:

- 99 registered sprites
- 54 recognition templates
- 10 supported entity classes, including pigs

Implemented descriptor-based template shortlisting to reduce
the cost of exhaustive appearance classification.

## 3. Contextual entity perception

Integrated:

- Slingshot-relative bird search regions
- Bird component association
- Contextual appearance verification
- Adaptive terrain segmentation
- Candidate-first pig detection
- Bird fragment suppression
- Entity reconciliation
- Recognition caching
- Terrain caching
- Bird recovery caching

Contextual evidence prevents grass fragments from being
accepted as pigs solely because of appearance similarity.

The refined production perception pipeline passed all four
original scene regressions.

The previously failing shadow scene improved from detecting
zero birds to detecting four birds and eight pigs.

## 4. Active perception

Passive perception remained unreliable for smaller pigs
partially hidden by grass.

Instead of repeatedly adjusting color and pixel thresholds,
implemented active perception through native camera controls.

The inspection pipeline:

1. Captures the overview.
2. Activates native zoom.
3. Pans the camera to expose additional regions.
4. Detects entities in higher-resolution observations.
5. Registers observations against the overview.
6. Projects detections into overview coordinates.
7. Reconciles detections across observations.
8. Restores the original gameplay camera.

Introduced transformation validation to distinguish actual
camera movement from stationary backgrounds and interface elements.

The camera diagnostic measured approximately 1.445x native
magnification with registration errors near 0.2 pixels.

Restoration recovered the identity transformation on the
recorded diagnostic sequence.

## 5. Multiview pig recognition

Implemented scale-aware sprite searches and multiview entity
association.

An initial inspection experiment produced excessive false
positives by matching small templates against grass.

Introducing scale-aware template sizes reduced detections to
the two genuine pigs in the diagnostic scene.

Both pigs were detected in the overview, zoomed, and panned
observations.

Projected detections achieved a best bounding-box IoU of
0.8403 against their overview counterparts.

Shared template-response evaluation reduced redundant
computations while preserving the detected bounding boxes.

## 6. Persistent bird inventory

Developed event-driven bird lifecycle bookkeeping.

Bird states:

- Waiting
- Loaded
- Launched
- Spent

Inventory consumption is associated with confirmed launch
events rather than instantaneous detection counts.

Duplicate events are rejected.

Introduced spatial inventory consensus to handle intermittent
detections and animation-induced movement.

Elliptical association gates improved matching of waiting birds
that move vertically between animation frames.

A recorded twelve-frame inventory failure was investigated.
The association correction consolidated split tracks into
three persistent waiting-bird tracks.

## 7. Terminal outcome recognition

Identified a regression after a change in gameplay resolution
and terminal-screen appearance.

Improved terminal-state recognition and result stabilization.

The system distinguishes gameplay, victory, defeat, and
unresolved observations rather than assuming that a missing
pig count represents victory.

Validated live two-star victory recognition.

Introduced score-digit segmentation recovery for connected
glyphs and additional calibrated recognition templates.

Four recorded campaign results were successfully recognized:

- 32020
- 32020
- 40540
- 40460

These results were used to prepare a verified campaign
experience history.

The calibration replay is not an independent OCR test set.

## 8. Autonomous campaign orchestration

Implemented autonomous execution across repeated attempts.

The controller supports:

- Shot execution
- Post-shot verification
- Adaptive opening-shot selection
- Persistent attempt history
- Terminal result recognition
- Three-star mastery decisions
- Automatic retries after insufficient stars
- Automatic progression after mastery
- Failure reporting

The mastery objective is three stars, not ordinary victory.

Earlier campaign testing achieved four victories across
five attempts, but none achieved three stars.

A subsequent campaign achieved its first three-star victory
and automatically advanced to the next level.

## 9. First autonomous mastery milestone

Campaign:
data/gameplay/phase67_mastery_20261219_093734/

Results:

- Levels started: 2
- Levels mastered: 1
- Attempts started: 3
- Terminal attempts: 2
- Victories: 2
- Three-star victories: 1
- Shots executed: 2
- Elapsed time: 129.905 seconds

The campaign stopped during perception preparation on the
next level, before executing a shot there.

This demonstrates autonomous mastery and advancement,
but not yet reliable consecutive level mastery.

## 10. Camera preparation reliability

Investigated repeated camera restoration failures.

The investigation showed that some reported camera failures
were actually incomplete entity recognition.

Separated camera calibration from perception completeness.

Once camera geometry is stable, the controller reobserves
without unnecessarily repeating camera zoom operations.

Unresolved preparation frames are saved for offline diagnosis.

This exposed the actual cross-level blocker:

loaded_bird_unverified

## 11. Occlusion-aware loaded-bird recovery

Discovered that the slingshot partially occludes the loaded
bird, causing a 13x12 pixel red fragment to be classified
incorrectly as Terence.

Implemented a bounded, localized appearance recovery pass
around the slingshot anchor.

Recovery requires:

- A rejected bird candidate near the anchor
- Valid candidate dimensions
- Full-template-bank recognition
- Species agreement with the original candidate
- Minimum appearance score of 0.76
- Minimum classification margin of 0.04
- Spatial overlap with the original fragment
- Successful contextual verification

Recovery is skipped when a loaded bird is already verified.

A dedicated recognition cache avoids repeated template
evaluation when the anchor region remains unchanged.

## 12. Final regression results

Ten previously failing preparation frames were replayed.

- Loaded bird recovered: 9/10
- Correct complete scene: 8/10
- Pig count preserved: 10/10
- Cold verification median: 65.927 ms
- Warm verification median: 1.219 ms

Remaining failures:

### Attempt 04

The loaded bird was recovered successfully, but one waiting
bird remained undetected.

Expected birds: 3
Observed birds: 2

### Attempt 06

Loaded-bird recovery did not produce an accepted detection.

Expected birds: 3
Observed birds: 2

The rejection must be investigated before changing thresholds.

## 13. Remaining limitations

- Loaded-bird recovery is not yet reliable across all frames.
- Recovery of all nine bird species under occlusion is unverified.
- Empty-slingshot false-positive rates are unmeasured.
- Small-pig recognition remains scene-dependent.
- Active inspection remains relatively expensive.
- Some terminal shot lifecycle records remain uncertain.
- Score recognition requires independent held-out evaluation.
- Persistent workers and campaign throughput optimization
  remain future work.
- Consecutive three-star mastery remains unverified.

## 14. End-of-day status

The last confirmed full-suite run reported 4,679 passing tests.

Five additional loaded-recovery test functions passed in
an isolated mocked environment. The final full-suite total
after the latest changes has not been supplied.

Phase 6.7 remains open.

## 15. Next session

1. Replay and diagnose attempts 04 and 06.
2. Complete the loaded-bird and queue regression tests.
3. Validate empty slingshots and additional bird species.
4. Resume from the current physical level.
5. Demonstrate consecutive autonomous level mastery.
6. Investigate remaining lifecycle accounting inconsistencies.
7. Benchmark campaign throughput.
8. Complete the Phase 6.7 milestone.
