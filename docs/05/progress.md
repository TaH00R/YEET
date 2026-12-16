# Autonomous Gameplay and Dynamic Physics

## Objective

Develop an autonomous gameplay agent capable of completing levels, retrying unsuccessful strategies, optimizing for three stars and automatically progressing through the game.

Extend the existing analytical physics engine with rigid-body dynamics and simulation-based strategic planning.

## Implementation

### 1. Material perception and reconstruction

- Material-based block segmentation.
- Rectangular primitive extraction.
- Composite structure decomposition.
- Seam-based block separation.
- Numba-accelerated decomposition.
- Integration with the world reconstruction pipeline.

The accelerated decomposition produced pixel-identical results across nine reference levels.

### 2. Autonomous gameplay

Implemented the complete gameplay loop:

- Game window focusing.
- Camera preparation and stabilization.
- World reconstruction.
- Strategic shot planning.
- Pre-launch scene validation.
- Automatic projectile execution.
- Post-shot observation.
- Camera recovery.
- Terminal outcome handling.

### 3. Outcome recognition

Implemented recognition of playing, paused, transition, victory and defeat states.

Added:

- Result animation stabilization.
- Current star classification.
- Score digit recognition.
- Result completion verification.
- Three-star mastery detection.
- Late terminal outcome recovery.

### 4. Autonomous level navigation

Implemented automatic retries and level progression.

The agent restarts after defeats and insufficient-star victories. Advancement is permitted only after a stabilized three-star victory.

Attempt histories and shot parameters are persisted for subsequent optimization.

### 5. Adaptive trajectory optimization

Implemented experience-guided strategy selection using previous scores, star counts and consumed birds.

Features include:

- Exploration and exploitation.
- Local parameter-space refinement.
- Alternative trajectory generation.
- Launch saturation awareness.
- Equivalent trajectory rejection.
- Previously attempted shot exclusion.

### 6. Cross-scale physics

Implemented canonical coordinate normalization to support different camera scales.

World geometry is transformed into canonical space before planning, allowing the original calibrated launch models to remain usable.

Selected pullback parameters are subsequently converted into screen coordinates.

### 7. Hybrid pig detection

Extended the original HSV-based detector with appearance-based recognition.

Implemented:

- Multiscale pig templates.
- Masked normalized correlation.
- Preliminary unmasked matching.
- Green-pixel validation.
- Non-maximum suppression.
- Hybrid detection merging.

All four selected regression images returned the expected pig counts. Intermittent recognition during live gameplay remains unresolved.

### 8. Rigid-body physics

Implemented from scratch:

- Two-dimensional vector mathematics.
- Circular and rectangular rigid bodies.
- Linear and angular dynamics.
- Moment of inertia.
- Contact impulses.
- Restitution.
- Coulomb friction.
- Penetration correction.

### 9. Collision geometry

Implemented:

- Circle-circle collisions.
- Circle-rectangle collisions.
- Oriented rectangle collisions.
- Separating Axis Theorem.
- Polygon intersection.
- Approximate contact manifolds.
- Bounding-volume filtering.
- Sweep-and-prune broad-phase collision detection.

Sweep-and-prune produced identical candidate pairs to brute-force enumeration across all benchmarked scenes.

### 10. Dynamic simulation

Implemented a deterministic, independently cloneable simulation world.

Features include:

- Fixed-timestep integration.
- Adaptive substeps.
- Gravity.
- Static terrain colliders.
- Sloped surfaces.
- Iterative contact resolution.
- Resting-contact stabilization.
- Collision event recording.
- Immutable state snapshots.
- Mechanical energy measurements.

Validated free fall, rolling motion, stacked structures, elastic collision chains and high-speed impacts.

### 11. Dynamic destruction

Integrated collision events with existing material and pig damage models.

Implemented impact filtering, duplicate collision suppression, material-dependent destruction, pig elimination and destroyed-body removal.

Successfully demonstrated indirect pig elimination through rolling objects and chained collisions.

### 12. Simulation-based planning

Integrated the dynamic simulator into the existing analytical planning pipeline.

The planner generates analytical candidates, selects a bounded shortlist, constructs independent simulation worlds and predicts destruction.

A no-shot baseline simulation identifies spontaneous destruction caused by unstable reconstructed geometry.

Three execution modes are available:

| Mode | Behavior |
|---|---|
| `off` | Original analytical planner |
| `observe` | Evaluate dynamic predictions without changing the selected shot |
| `select` | Permit dynamic reranking when reliability checks pass |

### 13. Live gameplay validation

The first live dynamic prediction experiment successfully predicted both pig eliminations on level 003.

| Metric | Result |
|---|---:|
| Canonical pullback | 52.8 px |
| Launch angle | 36.4° |
| Analytical predicted eliminations | 1 |
| Dynamic predicted eliminations | 2 |
| Actual eliminations | 2 |
| Birds consumed | 1 |
| Score | 40,260 |
| Stars | 2 |

The experiment demonstrated successful prediction of level completion, but not three-star mastery.

### 14. Autonomous three-star progression

Level 003 was subsequently mastered using the adaptive analytical planner.

| Metric | Result |
|---|---:|
| Attempts | 9 |
| Total launches | 14 |
| Winning pullback | 67.5 px |
| Winning angle | 64.5° |
| Winning score | 41,090 |
| Birds consumed in winning attempt | 1 |
| Stars | 3 |
| Automatic advancement | Successful |

The controller automatically advanced to level 004.

### 15. Current limitations

- Inconsistent pig recognition across consecutive observations.
- Incorrect remaining bird inventory.
- Incomplete terrain reconstruction.
- Approximate physical geometry and material parameters.
- Residual velocities in resting structures.
- Repeated ineffective follow-up shots.
- Missing state-dependent shot memory.
- Expensive dynamic simulation.
- Uncalibrated dynamic ranking weights.
- No dynamic TNT explosion simulation.

Level 004 remains unresolved because the agent repeatedly selected the same ineffective trajectory.

## Final status

| Metric | Result |
|---|---:|
| Previous passing tests | 1,491 |
| Current passing tests | 2,703 |
| New passing tests | 1,212 |
| Regression runtime | 5.31 s |
| Mastered levels | 3 |
| Machine-verified mastered levels | 2 |
| Manually confirmed mastered levels | 1 |
| Highest reached level | 004 |

## Conclusion

Day 05 established a functioning autonomous gameplay agent with adaptive retries, cross-scale physics, three-star outcome recognition, automatic advancement and experimental dynamic physics-based planning.

The agent is capable of mastering individual levels, but general three-star performance remains unverified.

Day 06 will focus on robust perception, temporal entity tracking, terrain reconstruction and consistent bird inventory management.