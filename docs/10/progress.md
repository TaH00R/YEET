# Ability-Aware Planning and Autonomous Execution

**Date:** December 24–26, 2026
**Project:** YEET
**Status:** Planning complete in shadow mode; live integration pending

## 1. Objectives

- Model standard bird abilities.
- Introduce special ability variants.
- Predict multi-branch projectile trajectories.
- Evaluate collisions before and after activation.
- Integrate structural damage predictions.
- Optimize ability activation timing.
- Estimate species-aware projectile mass.
- Model resistance-aware area effects.
- Discover ability-exclusive trajectories.
- Introduce guarded ability activation.
- Integrate ability planning into autonomous gameplay.

## 2. Standard Ability Prediction

Implemented an extensible analytical prediction framework
for standard bird abilities.

| Ability | Prediction model |
|---|---|
| Ordinary | Ballistic trajectory |
| Accelerate | Velocity amplification |
| Split | Three independent projectile branches |
| Explode | Radial area influence |
| Egg drop | Egg trajectory and bird recoil |
| Boomerang | Horizontal velocity reversal approximation |
| Inflate | Radial influence |
| Bubble lift | Contact-triggered area influence |

Flight branches maintain continuous positions at activation
and use independent local projectile trajectories.

All ability parameters remain provisional until calibrated
against observed gameplay.

## 3. Collision-Aware Ability Evaluation

Integrated ability predictions with the existing analytical
collision detection and structural destruction systems.

The evaluator supports:

- Pre-activation collision detection.
- Cancellation of activation after collision or ground contact.
- Independent post-activation flight branches.
- Absolute collision timestamps.
- Ground termination.
- Approximate branch mass distribution.
- Contact-triggered effects.
- Deduplication of predicted destroyed and eliminated entities.

Structural destruction estimates reuse the existing support
graph, material resistance and secondary-impact models.

Separate branch outcomes are combined without jointly
simulating their dynamic interactions.

## 4. Activation Timing Optimization

Implemented bounded coarse-to-fine numerical search.

| Parameter | Default |
|---|---:|
| Initial activation samples | 16 |
| Refinement samples | 9 |
| Refinement rounds | 2 |
| Maximum evaluations per launch | 35 |
| Minimum activation time | 0.10 s |
| Collision margin | 0.03 s |

Ordinary flight is retained as a baseline.

An active prediction is selected only when it is productive
and improves estimated utility over ordinary flight.

## 5. Multi-Launch Planning

Integrated activation optimization with the existing
world planner and trajectory ranking pipeline.

The system reconstructs projectile trajectories from
ranked pullback distances and launch angles.

Each shortlisted trajectory receives an independent
activation timing search.

The ordinary planner remains available independently
of the ability-aware planning system.

## 6. Special Ability Prediction

Introduced analytical models for:

- Shockwave.
- Target-directed velocity redirection.

Shockwave prediction generates a radial area influence
centered on the activation position.

Target-directed prediction redirects the projectile
velocity toward an explicitly supplied target.

The level census identified 19 Shockwave ability instances.

Target-directed prediction is not automatically assigned
to Red birds. Identification of Red's actual special
variants remains pending.

Target-directed activation search and loop prediction
remain unimplemented.

## 7. Species-Aware Projectile Mass

Replaced the fixed-mass assumption within the shadow
ability world planner with a size-based mass estimate.

The model estimates relative mass using detected
projectile radius and an optional species density multiplier.

Default configuration:

| Parameter | Value |
|---|---:|
| Reference mass | 10.0 |
| Reference radius | 14.0 px |
| Minimum mass ratio | 0.25 |
| Maximum mass ratio | 4.0 |
| Default density multiplier | 1.0 |

Unknown species retain the reference mass.

The model does not claim experimentally calibrated
species masses. Camera-scale normalization and empirical
calibration remain necessary.

## 8. Resistance-Aware Area Damage

Implemented experimental area damage scoring using
bounded damage budgets.

The model accounts for:

- Spatial influence.
- Pig variant resistance.
- Block material strength.
- Damage budget distribution.
- Indestructible terrain.
- Duplicate reward exclusion.

Total allocated damage cannot exceed the configured budget.

Area-effect estimates contribute fractional planning utility
without being reported as confirmed eliminations.

Default damage budgets are zero. Experimental damage
scoring requires explicit configuration.

## 9. Ability-Exclusive Exploration

Expanded launch generation beyond ordinary shortlisted
trajectories.

Default exploration grid:

- Three pullback distances.
- Five launch angles.
- Maximum of 15 additional launches.

When combined with the eight ordinary shortlisted launches,
the planner evaluates up to 23 launch trajectories.

Previously generated launches are excluded from exploration.

A synthetic regression test demonstrated a trajectory
that misses under ordinary flight but becomes productive
after acceleration.

## 10. Activation Policy

Implemented a one-shot activation gate using recorded
release timestamps.

Activation authorization requires:

- Matching shot identity.
- Matching bird identity.
- Focused game window.
- Active gameplay phase.
- Confirmed flight.
- Ready ability state.
- Fresh observations.
- Valid activation timing window.

The gate accounts for release timestamp uncertainty
and permanently cancels expired or invalid requests.

The current gate provides shadow authorization only.
It does not send mouse input.

## 11. Implementation Files

Physics:

- src/yeet/physics/ability_prediction.py
- src/yeet/physics/special_ability_prediction.py
- src/yeet/physics/projectile_mass.py
- src/yeet/physics/area_damage.py

Planning:

- src/yeet/planning/ability_evaluation.py
- src/yeet/planning/ability_search.py
- src/yeet/planning/ability_planner.py
- src/yeet/planning/ability_exploration.py
- src/yeet/planning/ability_world_exploration.py

Control:

- src/yeet/control/ability_activation.py

Benchmarks:

- benchmarks/ability_planning_experiment.py
- benchmarks/ability_exploration_experiment.py

## 12. Regression Verification

Day 13 introduced 109 ability-related tests.

Day 14 introduced 98 additional tests.

Final Day 14 regression result:

- Total tests: 5064
- Passed: 5064
- Failed: 0
- Execution time: 10.33 seconds

## 13. Day 15 — Live Integration

Status: Pending.

Remaining objectives:

- Integrate exploratory ability planning with live perception.
- Verify loaded-bird identity.
- Execute planned launches.
- Introduce lightweight flight tracking.
- Connect activation authorization to controlled input.
- Observe post-shot structural changes.
- Evaluate predicted versus actual outcomes.
- Demonstrate autonomous multi-shot gameplay.

## 14. Current Limitations

Ability parameters remain analytical approximations.

Area damage budgets have not been independently calibrated.

Dynamic interactions between projectile branches are not
jointly simulated.

Exploration uses a bounded grid and may miss narrow
productive trajectories.

Special variant identification is incomplete.

Live activation timing has not been verified.

Current execution policy: SHADOW ONLY.