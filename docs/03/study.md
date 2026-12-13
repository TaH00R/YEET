# Study Notes

## 1. Classical mechanics

Studied constant-acceleration motion, projectile trajectories and the relationship between position, velocity, gravity and time.

Key concepts:

- Cartesian coordinate systems
- Screen coordinates versus physics coordinates
- Vector decomposition
- Initial conditions
- Velocity and acceleration
- Projectile range and apex
- Kinetic energy and momentum

## 2. Numerical methods

Studied numerical approximation of differential equations through:

- Explicit Euler integration
- Semi-implicit Euler integration
- Fourth-order Runge-Kutta integration
- Local and global truncation error
- Numerical convergence
- Floating-point error
- Accuracy versus computational cost

Analytical solutions were used as references for evaluating numerical integration.

## 3. Inverse problems

Studied how to recover launch conditions from desired projectile destinations.

Implemented inverse ballistic calculations using quadratic equations and numerically stable root selection.

Key concepts:

- Multiple valid ballistic solutions
- Reachability
- Minimum launch velocity
- Numerical cancellation
- Forward and inverse models

## 4. Regression and parameter estimation

Studied least-squares regression for recovering physical parameters from noisy observations.

Implemented linear and quadratic regression using centered data and normalized timestamps.

Key concepts:

- Residuals
- Sum of squared errors
- Root mean squared error
- Coefficient of determination
- Parameter identifiability
- Observation noise
- Shared parameter estimation
- Joint regression

Experiments demonstrated that longer observation intervals provide substantially more information about gravitational acceleration.

## 5. Computer vision and tracking

Studied model-based object tracking using:

- HSV colour segmentation
- Morphological closing
- Connected-component analysis
- Candidate filtering
- Motion hypotheses
- Physics-based data association
- Trajectory refinement
- Independent localization evaluation

A physical motion model was used to distinguish flying birds from stationary objects and unrelated detections.

## 6. Supervised learning

Constructed labelled training examples containing commanded pullback displacement and measured projectile launch velocity.

Compared linear, axis-specific, saturating and rotated saturating regression models.

Key concepts:

- Feature representation
- Target variables
- Model inductive bias
- Parameter fitting
- Grid search
- Leave-one-out cross-validation
- Model selection
- Generalization
- Saturation and nonlinear response
- Analytical model inversion

The experiments demonstrated that incorporating physical knowledge can substantially improve predictions without requiring a neural network.

## 7. Numerical optimization

Studied action-space optimization for autonomous control.

Implemented coarse search followed by increasingly fine local refinement to minimize predicted target error.

Real gameplay experiments demonstrated the difference between numerical optimization error and physical model error.

A nearly perfect theoretical solution can still produce a measurable real-world miss because of calibration uncertainty, input quantization and model limitations.

## 8. Collision detection

Studied continuous collision detection for ballistic trajectories.

Key concepts:

- Axis-aligned bounding boxes
- Broad-phase collision detection
- Narrow-phase collision detection
- Boundary intersection
- Swept trajectory bounds
- Collision tunnelling
- Tangential intersections
- Earliest impact selection
- Conservative geometric approximation

Implemented analytical boundary intersection to avoid relying exclusively on discrete simulation steps.

## Main lesson

A useful game-playing agent requires more than a neural network.

Combining physics, numerical methods, computer vision, statistical estimation and optimization provides a structured approach to learning and controlling an environment.

The most important lesson from Day 3 was to evaluate models using actual gameplay rather than trusting theoretical predictions alone.