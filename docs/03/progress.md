# Physics, Calibration and Autonomous Control

## Objective

Build the first version of YEET's physics subsystem and use real gameplay observations to learn how the Angry Birds slingshot behaves.

The ultimate objective is to convert a desired target coordinate into executable mouse controls without manual aiming.

## Implementation

### Analytical physics

- Constant-gravity projectile motion
- Position and velocity evaluation
- Trajectory sampling
- Apex, maximum height, landing time and horizontal range
- Inverse ballistic solutions
- Minimum launch speed estimation
- Numerically stable quadratic solutions

### Numerical integration

Implemented three numerical integration methods:

- Explicit Euler
- Semi-implicit Euler
- Fourth-order Runge-Kutta

Compared their accuracy, convergence and computational costs against analytical solutions.

Analytical motion remains the default for ordinary projectile trajectories. Numerical integration is available for future nonlinear dynamics.

### Physics calibration

Implemented least-squares regression to recover projectile origin, velocity and gravitational acceleration from timestamped observations.

Individual flight measurements were initially sensitive to observation duration and measurement noise.

A shared-gravity regression model was subsequently implemented to estimate a common gravitational acceleration across multiple recorded flights.

The resulting calibrated gravity was 233.456866 px/s², estimated from 144 observations across five flights.

### Gameplay acquisition

Implemented timestamped gameplay recording and mouse release measurement.

The system records the beginning and completion of the mouse release command and uses their midpoint as an estimated release timestamp.

Batch recording allows multiple controlled launches to be collected without manual interaction between experiments.

### Automatic flight tracking

Implemented red-bird segmentation, connected-component candidate extraction and physics-based trajectory association.

The tracker generates candidate trajectories and identifies detections consistent with ballistic motion.

On the manually annotated reference flight:

- Matched-frame recall: 97.50%
- Localization RMSE: 3.244275 px
- Median localization error: 2.698049 px
- Predictions within 5 px: 92.31%

This eliminated manual annotation from subsequent calibration experiments.

### Launch model

Collected an initial dataset of 15 controlled launches and expanded it to 27 configurations.

Implemented and compared four regression models:

- Scalar linear regression
- Axis-specific linear regression
- Saturating linear regression
- Rotated saturating regression

The rotated saturating model achieved the lowest leave-one-out validation error.

Final learned parameters:

- Velocity gain: 8.884686 s⁻¹
- Maximum model speed: 541.965841 px/s
- Saturation distance: 61 px
- Angular correction: 0.928911°
- Validation velocity RMSE: 11.505789 px/s

Implemented analytical model inversion to recover pullback displacement from a desired launch velocity.

### Autonomous targeting

Implemented a launch-position regression model to account for changes in projectile origin caused by slingshot displacement.

Implemented a numerical shot planner using coarse action-space search followed by local refinement.

YEET successfully calculated, executed, recorded and evaluated its first autonomously aimed shot.

The first shot achieved a vertical targeting error of 13.034932 pixels.

### Continuous collision detection

Implemented analytical collision detection between ballistic projectiles and stationary axis-aligned bounding boxes.

The implementation supports:

- Continuous boundary intersection
- Thin-obstacle detection
- Initial overlap
- Tangential contact
- Conservative projectile-radius expansion
- Earliest collision selection
- Hypothetical trajectory intersection enumeration
- Impact velocity, momentum and kinetic energy
- Broad-phase trajectory-bound filtering

The optimized implementation achieved up to 13.27× speedup over exhaustive obstacle testing in synthetic workloads.

## Verification

- Total passing tests: 1,141
- Tests added during Day 3: 333
- Overall statement coverage: 90%
- Collision tests: 36
- Collision module coverage: 95%
- Benchmark correctness mismatches: 0
- Ruff linting: passed

## Limitations

The calibrated physics parameters depend on the current camera scale, game configuration and bird type.

Mouse release timestamps approximate input timing rather than exact game-engine detachment.

The automatic tracker has been independently validated against one manually annotated flight.

The launch model has limited training coverage and may not generalize to substantially different game configurations.

Collision detection currently supports stationary axis-aligned rectangles and conservative radius expansion.

Collision response, structural collapse, material destruction and dynamic rigid-body interactions are not implemented.

The collision subsystem has not yet been integrated into autonomous shot selection or validated against real gameplay collisions.

## Outcome

Physics V1 is complete as an independently tested subsystem.

YEET can learn projectile dynamics from gameplay, collect supervised training data automatically, predict launch conditions, execute targeted shots and calculate theoretical first collisions.

The next development phase will focus on integrating collision prediction into world-aware shot selection and modelling structural destruction.