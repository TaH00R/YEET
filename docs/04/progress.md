# Progress

## Objective

Extend the existing projectile physics engine into a complete offline strategic planning system capable of predicting the consequences of possible shots and selecting actions based on predicted destruction and pig elimination.

## Summary

Day 4 was primarily focused on connecting physics with decision-making.

The original projectile planner could calculate how to hit an intended target, but it had no understanding of whether hitting that target was strategically useful.

Today's implementation introduces collision-aware trajectory search, structural engineering, material damage, cascading collapse and strategic shot ranking.

Apparently building an Angry Birds AI requires studying the structural integrity of buildings occupied by green pigs.

## Completed tasks

### Collision-aware trajectory planning

- [x] Screen-to-slingshot coordinate transformations
- [x] Continuous collision detection
- [x] Collision-aware shot evaluation
- [x] Bird radius compensation
- [x] Effective collision position
- [x] Effective flight duration
- [x] Obstacle-aware trajectory filtering

### Trajectory optimization

- [x] Coarse control-space sampling
- [x] Beam-based trajectory search
- [x] Progressive local refinement
- [x] Candidate diversity preservation
- [x] Duplicate control elimination
- [x] FAST, BALANCED and PRECISE search configurations
- [x] Multiple candidate trajectories per target

### Collision engine optimization

Profiling identified continuous collision detection as the dominant trajectory search bottleneck.

Implemented:

- [x] Scalar arithmetic in collision hot paths
- [x] Reduced temporary object allocation
- [x] Horizontal time-window pruning
- [x] Vertical trajectory range rejection
- [x] Precomputed expanded bounding boxes
- [x] Immutable reusable collision scenes
- [x] Early collision-time upper bounds
- [x] Deferred collision result construction
- [x] Randomized differential correctness testing

The optimized collision engine achieved up to a 9.29x improvement in median search latency and an 11.71x improvement in P99 latency.

### Material physics

- [x] Material-specific physical properties
- [x] Normalized mass estimation
- [x] Density-dependent behavior
- [x] Material resistance
- [x] Restitution
- [x] Indestructible terrain representation
- [x] Explosive material representation

The material model supports ice, wood, stone, TNT, terrain and unknown materials.

### Impact mechanics

- [x] One-dimensional collision response
- [x] Momentum conservation
- [x] Collision impulse
- [x] Post-impact velocity prediction
- [x] Energy dissipation
- [x] Energy transfer
- [x] Material-dependent destruction thresholds
- [x] TNT detonation detection

### Structural support graphs

- [x] Directed support graph representation
- [x] Horizontal contact overlap
- [x] Vertical contact tolerance
- [x] Grounded entity detection
- [x] Terrain support
- [x] Ground reachability
- [x] Support removal analysis
- [x] Structural target ranking

The support graph allows the planner to identify important load-bearing blocks and predict which entities become disconnected after removing a support.

### Individual structural stability

- [x] Support contact intervals
- [x] Support regions
- [x] Center-of-mass stability checks
- [x] Stability tolerance
- [x] Cascading failure prediction
- [x] Collapse waves
- [x] Baseline instability exclusion

An object can now be considered unstable even when it remains connected to the ground through another object.

### Structural load distribution

- [x] Mass-weighted center of mass
- [x] Applied load representation
- [x] Moment calculation
- [x] Top-to-bottom load propagation
- [x] Approximate support reactions
- [x] Mass conservation
- [x] Moment conservation
- [x] Load-induced toppling prediction
- [x] Load-aware collapse simulation

The model accounts for the weight of objects resting on other objects instead of treating every block independently.

### Falling debris

- [x] Analytical vertical falling motion
- [x] Falling distance calculation
- [x] Falling duration prediction
- [x] Impact speed prediction
- [x] Falling object kinetic energy
- [x] First overlapping collision target
- [x] Ground collision detection
- [x] Secondary material damage

The existing calibrated gravity is reused for falling debris calculations.

### Pig damage

- [x] Variant-specific physical properties
- [x] Pig mass estimation
- [x] Resistance energy
- [x] Direct impact damage
- [x] Secondary impact damage
- [x] Elimination prediction
- [x] Support for all six pig variants

The damage model distinguishes between ordinary pigs, helmeted pigs and king pigs.

### Unified destruction simulation

- [x] Initial impact evaluation
- [x] Direct block destruction
- [x] Direct pig elimination
- [x] Structural load recalculation
- [x] Cascading structural instability
- [x] Falling debris collision prediction
- [x] Secondary destruction
- [x] Secondary pig elimination
- [x] Repeated collapse rounds
- [x] Predicted reward calculation

The simulation maintains separate sets of destroyed blocks, fallen blocks, eliminated pigs and fallen but surviving pigs.

Losing support does not automatically imply destruction.

### Strategic shot evaluation

- [x] Independent planning package
- [x] Shot candidate representation
- [x] Actual collision target representation
- [x] Destruction simulation integration
- [x] Configurable evaluation weights
- [x] Predicted reward calculation
- [x] Strategic utility calculation
- [x] Level-completion bonus
- [x] Flight-duration penalty

Initial evaluation weights:

| Outcome | Weight |
|---|---:|
| Eliminated pig | 5,000 |
| Destroyed block | 500 |
| Fallen block | 100 |
| Fallen surviving pig | 250 |
| Level completion | 10,000 |
| Flight duration | -25/s |

These are heuristic planning weights rather than the exact scoring rules of Angry Birds.

### Intelligent shot ranking

- [x] Batch candidate evaluation
- [x] Utility-based ranking
- [x] Deterministic tie-breaking
- [x] Productive candidate statistics
- [x] Completion candidate statistics
- [x] Duplicate candidate validation
- [x] Empty candidate handling

### End-to-end strategic planning

- [x] World geometry conversion
- [x] Multi-target trajectory generation
- [x] Full collision scene construction
- [x] Actual first-impact detection
- [x] Collision-time velocity extraction
- [x] Trajectory-to-candidate conversion
- [x] Candidate deduplication
- [x] Strategic ranking integration
- [x] Best slingshot control selection
- [x] End-to-end integration tests

## Implementation structure

```
src/yeet/
├── physics/
│   ├── collision.py
│   ├── collision_coordinates.py
│   ├── collision_planner.py
│   ├── trajectory_search.py
│   ├── materials.py
│   ├── impact.py
│   ├── damage.py
│   ├── support_graph.py
│   ├── structural_analysis.py
│   ├── stability.py
│   ├── structural_load.py
│   ├── loaded_collapse.py
│   ├── falling.py
│   ├── secondary_damage.py
│   ├── pig_damage.py
│   └── destruction.py
└── planning/
    ├── __init__.py
    ├── candidate.py
    ├── evaluation.py
    ├── ranking.py
    ├── trajectory_adapter.py
    └── planner.py
```

## Current planning pipeline

```
represented world state
        |
coordinate transformation
        |
multi-target trajectory search
        |
continuous collision detection
        |
trajectory-to-candidate adapter
        |
candidate deduplication
        |
direct impact prediction
        |
structural collapse prediction
        |
secondary damage prediction
        |
strategic utility evaluation
        |
deterministic shot ranking
        |
selected slingshot controls
```

The planner is currently offline. It operates on represented world entities and does not yet independently observe, plan and execute a complete gameplay turn.

## Verification

```
1302 passed in 1.95s
```

Tests at the beginning of Day 4: 1,141.

Tests added: 161.

All final Ruff linting and formatting checks passed.

## Performance summary

| Metric | Result |
|---|---:|
| Collision search speedup | 9.29x |
| Collision search P99 improvement | 11.71x |
| Successful synthetic destruction simulation | 59.78 us average |
| Strategic ranking throughput | 31,365 shots/s |
| End-to-end planning, 30 entities | 387.261 ms |
| Trajectories evaluated, 30 entities | 18,669 |

Detailed experimental results are available in `benchmarks.md`.

## Known limitations

- Material and pig resistance parameters are not calibrated against real gameplay.
- Collision response is approximated in one dimension.
- Impact damage does not accumulate.
- Terrain collision response does not yet fully model immovable objects.
- Structural geometry uses axis-aligned bounding boxes.
- Contact friction, compression and rotational dynamics are not modeled.
- Support reaction distribution is approximate.
- Falling debris moves vertically without rotation.
- Falling objects are not simulated simultaneously.
- Fallen entities are removed from the static support model rather than physically repositioned.
- TNT explosion propagation is not implemented.
- Pig mass assumptions differ between structural and damage models.
- Target-centered trajectory search may miss strategically valuable glancing attacks.
- Candidate deduplication may reduce trajectory coverage.
- Bird-specific abilities are not integrated into the planner.
- Strategic rewards are heuristic estimates.
- Multi-shot lookahead is not implemented.
- The complete planning pipeline has not been validated on actual gameplay.

## Day 5 objectives

- [ ] Construct complete level states from visual observations
- [ ] Integrate detected entities with the strategic planner
- [ ] Load calibrated launch models
- [ ] Automatically generate strategic shots
- [ ] Execute selected slingshot controls
- [ ] Detect settled game states
- [ ] Observe resulting destruction
- [ ] Detect pig eliminations
- [ ] Compare predicted and actual outcomes
- [ ] Record gameplay observations for calibration and learning
- [ ] Establish an initial autonomous gameplay loop

## Status

Day 4 is complete for the revised implementation scope.

YEET now has a working offline physics-based strategic planning engine.

The next milestone is connecting the planner to the actual game and validating its predictions.

No autonomous three-star completion claims are being made yet.