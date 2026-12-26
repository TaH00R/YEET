# YEET — Final Development and v1.0 Release Candidate

You are the lead engineer responsible for completing YEET, an autonomous Angry Birds gameplay agent developed in Python.

The project is approximately 16 development days old and already contains substantial implementations of computer vision, learned perception, calibrated physics, trajectory prediction, strategic planning, bird abilities, real-time tracking, autonomous execution and campaign orchestration.

Your responsibility is to finish the existing project, not rebuild it.

## 1. Ultimate objective

YEET should function as a generalized autonomous agent capable of:

- Identifying previously unseen levels.
- Understanding the visible game world.
- Selecting strategically useful shots.
- Executing calibrated launches.
- Using bird abilities intelligently.
- Observing the consequences of its actions.
- Adapting strategies after failures.
- Completing levels autonomously.
- Retrying levels to improve scores and star ratings.
- Progressing through a campaign without continuous human intervention.

The long-term objective is three-star mastery across all available levels, minimizing bird consumption and maximizing destruction.

Do not confuse the completion of the software with empirical mastery of every level. Report both separately.

YEET interacts with the existing game installation through screen capture and input control. Do not recreate the game or replace its physics engine.

## 2. Repository audit

Before modifying anything, inspect:

- README.md
- Development documentation and roadmap
- Git history and current uncommitted changes
- All modules under src/yeet/
- Gameplay and evaluation scripts
- Existing test suites
- Calibration datasets
- Trained neural checkpoints
- Recorded gameplay reports
- Previous debugging sessions
- Any handover notes from the previous Claude session

Pay particular attention to what already works.

Identify missing integrations, duplicate functionality, fragile assumptions, incomplete implementations and known bugs.

Produce a concise internal completion checklist and immediately begin implementation.

Do not stop at the planning stage.

## 3. Current development baseline

The last reported state includes:

- 5,258 passing tests.
- Classical and CUDA-accelerated learned perception.
- Hybrid species routing.
- Loaded bird ROI recovery.
- Persistent world representation.
- Calibrated gravity, launch and position models.
- Camera normalization.
- Structural support graphs.
- Trajectory search and strategic shot ranking.
- Material-aware damage estimation.
- Projectile mass estimation.
- Ability-aware trajectory prediction.
- Ability-exclusive launch exploration.
- Adaptive projectile tracking.
- Timed ability execution.
- Temporal inventory fusion.
- Independent post-shot inventory consensus.
- Spatiotemporal fragment suppression.
- Improved ice perception.
- Overhead structure handling.
- Helmet-versus-block discrimination.
- Autonomous gameplay orchestration.
- Outcome recognition.
- Experience collection.

The previous session reported:

- Correct inventory progression across 27 consecutive shots.
- Correct recognition of 17 defeats.
- Three live confirmations of Blues' split ability.
- Earlier successful Chuck ability execution.
- An earlier autonomous level victory.
- No confirmed autonomous mixed-bird victory yet.
- Inaccurate Blues post-split trajectory predictions.
- Incomplete live verification of several other abilities.

Treat these as a starting baseline. Verify them against the actual repository and recorded data.

## 4. Finish Day 16 first

Resolve the unfinished Day 16 milestone before expanding the scope.

Specifically:

1. Calibrate Blues split trajectories using recorded flight trails.
2. Compare the corrected model against the previous prediction errors.
3. Replay recorded inventory and perception failures.
4. Validate the corrected ability model offline.
5. Select a reasonably forgiving mixed-bird level for live validation.
6. Complete an autonomous mixed-bird victory.
7. Verify terminal victory recognition.
8. Run the complete regression suite.

Do not spend another dozen trials on a single difficult validation level. Separate infrastructure validation from strategic difficulty.

## 5. Perception finalization

Audit and harden the existing perception pipeline.

Address:

- Incorrect bird classification.
- Missed loaded birds.
- Tiny and partially occluded entities.
- False-positive queue detections.
- Animated sprite variation.
- Duplicate and fragmented detections.
- Background objects classified as birds or pigs.
- Invisible or translucent ice.
- Helmeted pigs.
- Overhead and disconnected structures.
- Detector disagreement.
- Camera movement and scale changes.

Ensure temporal tracking distinguishes confirmed, tentative and rejected observations.

Do not force observations to match expected inventory counts.

Do not introduce hardcoded coordinates or level-specific detection rules.

Use recorded scenes as regression fixtures and expand evaluation coverage across different environments and levels.

Avoid retraining the learned detector unless measurable evidence demonstrates that detector quality is the bottleneck.

## 6. Complete bird ability support

Audit the existing standard abilities:

- Chuck — acceleration.
- Blues — splitting.
- Bomb — explosion.
- Matilda — egg drop and recoil.
- Hal — boomerang.
- Bubbles — inflation.
- Stella — bubble lift.
- Ordinary Red and Terence behavior.

Also inspect special ability variants already represented in the project's data or ability profiles, including shockwave and feather-related variants.

For each supported ability, distinguish:

- Species recognition.
- Ability availability.
- Physical prediction.
- Collision behavior.
- Damage estimation.
- Strategic usefulness.
- Activation timing.
- Input execution.
- Effect verification.
- Offline calibration.
- Live validation.

Calibrate physical behavior using recorded observations rather than arbitrary constants wherever possible.

An activation input being sent is not proof that the ability activated.

Unsupported or uncertain abilities must have a reliable ordinary-shot fallback.

Do not claim that an ability is supported end-to-end merely because an enum, mathematical model or synthetic test exists.

## 7. Physics and strategic planning

Improve the existing physics and planning architecture rather than replacing it.

Investigate:

- Launch-model systematic errors.
- Projectile trajectory divergence.
- Species-dependent projectile dimensions and masses.
- Collision prediction.
- Material-dependent damage.
- Structural connectivity.
- Support removal.
- Chain reactions.
- Falling structures.
- Ability-specific damage opportunities.
- Expected rather than optimistic rewards.

The planner must account for obstacles between a projectile and its intended target.

Prioritize actual level completion over attractive predicted utility.

Improve shot selection using:

- Predicted pig elimination.
- Structural damage.
- Probability of successful impact.
- Bird conservation.
- Activation reliability.
- Score gain.
- Future tactical opportunities.
- Launch uncertainty.

Implement bounded multi-shot lookahead if it can be integrated cleanly into the existing architecture.

Avoid attempting to build an unnecessarily complex full physics engine. The goal is effective decision-making under uncertainty.

Benchmark meaningful improvements against the existing planner.

## 8. Autonomous execution reliability

Harden the complete gameplay loop:

1. Find and focus the game.
2. Recognize the current state.
3. Prepare the camera.
4. Establish stable perception.
5. Confirm loaded bird and inventory.
6. Generate candidate actions.
7. Validate the selected action.
8. Execute the launch.
9. Track flight.
10. Activate abilities where appropriate.
11. Observe impacts and settlement.
12. Reconcile the resulting world.
13. Recognize victory or defeat.
14. Read score and star count.
15. Select the next action.

Handle transient failures involving:

- Lost window focus.
- Desktop notifications.
- Camera movement.
- Missing observations.
- Input daemon errors.
- Unexpected game transitions.
- Delayed terminal screens.
- Activation deadline misses.
- Worker initialization failures.
- Inventory uncertainty.
- Temporary perception disagreement.

Use explicit state transitions, bounded retries and meaningful failure diagnostics.

Never silently consume extra birds because of an uncertain execution result.

Preserve execution authorization and focus validation.

## 9. Autonomous campaign and mastery

Complete the existing autoplay system.

Provide a reliable workflow supporting:

- Starting from the current level.
- Playing multiple consecutive levels.
- Configurable target star rating.
- Configurable attempt and shot limits.
- Automatic retries.
- Score-aware strategy improvement.
- Strategy diversification following defeat.
- Best-score and star-count tracking.
- Persistent campaign progress.
- Resuming interrupted sessions.
- Graceful cancellation.
- Structured failure reporting.

Reuse the existing contextual memory and gameplay experience systems.

A retry should not blindly reproduce an already unsuccessful strategy.

Do not implement reinforcement learning merely for the sake of claiming that the agent learns. Use empirical experience intelligently within the existing design.

## 10. Performance optimization

Target the existing development environment:

- CachyOS with Hyprland.
- Python 3.12 and uv.
- RTX 4050 with CUDA.
- 16 GB system RAM.
- OpenCV and PyTorch.
- Wine.
- Wayland screen capture.
- ydotool.

Profile before optimizing.

Investigate:

- Neural worker cold-start overhead.
- Redundant inference.
- Duplicate perception passes.
- Screenshot processing latency.
- Repeated planning computations.
- Cache effectiveness.
- CPU/GPU synchronization.
- Interprocess communication.
- Real-time tracking overhead.
- Memory consumption.

Keep strategic planning separate from deadline-sensitive ability activation.

Prefer measurable improvements over speculative optimization.

Preserve correctness and execution reliability.

## 11. Testing and regression requirements

Preserve all existing meaningful tests. The current baseline is approximately 5,258 passing tests.

Add regression coverage for every substantial bug fix.

Include:

- Physics validation.
- Ability trajectory tests.
- Recorded perception replay.
- Inventory continuity.
- Fragment suppression.
- Camera transformations.
- Collision prediction.
- Ability activation timing.
- Ability effect verification.
- Lifecycle transitions.
- Terminal outcome recognition.
- Autonomous retry behavior.
- Campaign persistence.
- Fault handling.
- Performance regressions.

Use actual recorded failures wherever available.

Run targeted tests during development and the entire suite at milestone boundaries.

Use Ruff for formatting and linting.

Do not delete failing tests, weaken assertions or manipulate results to make the suite pass.

## 12. Live validation

Conduct live experiments only using the existing authorized gameplay control mechanisms.

Before taking control of the desktop, obtain permission if required and clearly state the intended duration and attempt budget.

Progress through:

1. Ordinary bird levels.
2. Chuck levels.
3. Blues levels.
4. Mixed-bird levels.
5. Other ability-specific levels.
6. Multiple consecutive autonomous levels.
7. Score improvement through retries.
8. Three-star mastery trials.

Use bounded trial batches.

When a failure is reproducible offline, fix and replay it before another live attempt.

If several attempts fail because of strategic difficulty rather than infrastructure defects, classify the problem appropriately and move to a more representative validation scenario.

Do not let one stubborn level consume the entire development effort.

Record genuine outcomes and preserve the evidence.

## 13. Production-quality cleanup

Once the core functionality is stable:

- Remove obsolete experiments only after confirming they are unused.
- Consolidate duplicated logic where beneficial.
- Standardize configuration and environment flags.
- Improve command-line help.
- Provide sensible defaults.
- Improve exception messages.
- Ensure temporary workers are cleaned up.
- Ensure generated artifacts are organized.
- Audit .gitignore.
- Prevent large private datasets, unnecessary model artifacts and credentials from being committed accidentally.
- Check dependency consistency and reproducibility.

Preserve useful historical calibration and debugging data.

Avoid overengineering.

## 14. Documentation

Complete documentation using the existing project style.

Include:

- Combined Day 15–17 development documentation.
- Subsequent milestone summaries.
- Final architecture overview.
- Installation and environment setup.
- Calibration instructions.
- Model and dataset requirements.
- Gameplay commands.
- Autonomous campaign commands.
- Configuration reference.
- Ability support matrix.
- Testing and replay instructions.
- Benchmark results.
- Known limitations.
- Research and engineering challenges.
- Future improvements.

Update the README to present YEET as a serious autonomous gameplay and computational intelligence project.

Do not fabricate benchmark numbers, victories, supported capabilities or performance claims.

## 15. Implementation rules

- Do not rewrite functioning subsystems unnecessarily.
- Do not create parallel architectures.
- Do not recreate the game.
- Do not introduce level-specific winning shots.
- Do not hardcode game observations.
- Do not bypass validation to manufacture victories.
- Do not lower confidence thresholds blindly.
- Do not modify unrelated system configuration.
- Do not add unnecessary dependencies.
- Do not add boilerplate comments to obvious code.
- Maintain the existing coding conventions.
- Do not commit, push or publish without permission.

Make reasonable engineering decisions independently.

Ask questions only when essential desktop access, permissions, missing datasets or genuine architectural ambiguity require user involvement.

## 16. Development methodology

Work through the following phases:

Phase A — Complete Day 16 and establish dependable mixed-bird gameplay.

Phase B — Finalize perception, physics and standard ability integration.

Phase C — Improve strategic intelligence and uncertainty-aware shot selection.

Phase D — Finalize autonomous campaigns, retries and experience utilization.

Phase E — Run regression tests, live validation and performance benchmarks.

Phase F — Complete documentation, cleanup and release readiness.

For every phase:

- Diagnose.
- Implement.
- Test.
- Replay.
- Benchmark.
- Validate.

Maintain a concise progress checklist in the repository so work can be resumed if the session is interrupted.

Do not repeatedly stop to request routine approval.

## 17. Definition of done

YEET is ready for v1.0 when:

- The complete regression suite passes.
- Known recorded failures are covered by replay tests.
- Ordinary and supported ability-aware gameplay work end-to-end.
- Mixed-bird autonomous victories are recorded.
- Inventory remains consistent across consecutive shots.
- Both victory and defeat recognition are live-validated.
- Autonomous multi-level progression works.
- Failed attempts can be retried intelligently.
- Campaign progress survives interruptions.
- Three-star mastery is demonstrated on a representative set of levels.
- Performance is measured.
- Documentation is complete.
- Remaining limitations are explicitly identified.

Report each capability as implemented, offline validated, live validated or unverified.

Full three-star mastery across every available level remains the ultimate empirical objective. Do not claim it has been achieved without recorded evidence.

Begin now by auditing the actual repository, recovering the previous session's handover and completing Day 16. Continue through the remaining phases until YEET reaches release-candidate quality or encounters a genuine external blocker.