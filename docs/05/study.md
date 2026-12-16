# Study Notes

## Autonomous Gameplay, Adaptive Optimization and Rigid-Body Dynamics

## 1. Closed-loop autonomous agents

An autonomous agent observes an environment, constructs a state representation, selects an action and observes the resulting state.

$$
s_t \rightarrow a_t \rightarrow s_{t+1}
$$

For YEET:

- $s_t$ represents the reconstructed game world.
- $a_t$ represents launch distance and angle.
- $s_{t+1}$ represents the observed post-shot world.

The agent repeatedly compares predicted outcomes against actual observations.

This feedback loop distinguishes autonomous gameplay from a static trajectory calculator.

## 2. Finite-state machines

A finite-state machine represents an environment using discrete states and permitted transitions.

YEET recognizes six primary states:

- Unknown.
- Paused.
- Playing.
- Transition.
- Victory.
- Defeat.

Game-state recognition determines which actions are valid.

For example, launching a bird during a transition or advancing before a result screen stabilizes would violate the controller's expected state transitions.

## 3. Normalized cross-correlation

Template matching measures the similarity between a reference template and a candidate image region.

Normalized cross-correlation is defined as:

$$
\rho =
\frac{
\sum_i (T_i-\bar{T})(I_i-\bar{I})
}{
\sqrt{
\sum_i(T_i-\bar{T})^2
\sum_i(I_i-\bar{I})^2
}
}
$$

Where:

- $T_i$ represents template pixels.
- $I_i$ represents image-region pixels.
- $\bar{T}$ and $\bar{I}$ represent their respective means.

Normalization reduces sensitivity to uniform brightness changes.

A score close to one indicates strong positive correlation.

## 4. Masked template matching

A mask excludes irrelevant pixels from the appearance comparison.

For binary mask weights $w_i$:

$$
\mu_T =
\frac{\sum_i w_iT_i}{\sum_i w_i}
$$

$$
\mu_I =
\frac{\sum_i w_iI_i}{\sum_i w_i}
$$

Masked normalized correlation becomes:

$$
\rho_M =
\frac{
\sum_i w_i(T_i-\mu_T)(I_i-\mu_I)
}{
\sqrt{
\sum_i w_i(T_i-\mu_T)^2
\sum_i w_i(I_i-\mu_I)^2
}
}
$$

Masking is particularly useful when detecting pigs whose surrounding background changes during gameplay.

A similarity threshold is not a calibrated probability of correctness.

Lowering the threshold can recover false negatives while increasing the possibility of false positives.

## 5. Intersection over Union

Intersection over Union measures overlap between two bounding regions.

$$
\operatorname{IoU}(A,B)
=
\frac{|A\cap B|}{|A\cup B|}
$$

IoU is commonly used in non-maximum suppression to eliminate duplicate detections.

YEET combines IoU and center-distance comparisons to merge geometric and appearance-based detections.

## 6. Temporal result stabilization

Result screens contain animations that temporarily change visible stars and digits.

The fraction of changed pixels between consecutive frames can be represented as:

$$
r =
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}(|I_i-J_i|>\tau)
$$

Where $\tau$ is the pixel-difference threshold.

A result is accepted only when the completion marker is visible and multiple consecutive observations satisfy the stability conditions.

## 7. Camera-scale normalization

The launch model operates in canonical pixel coordinates.

Let $s$ represent the observed camera scale.

The conversion from screen displacement to canonical displacement is:

$$
\Delta\mathbf{x}_c
=
\frac{\Delta\mathbf{x}_s}{s}
$$

The inverse transformation is:

$$
\Delta\mathbf{x}_s
=
s\Delta\mathbf{x}_c
$$

Pullback distance transforms as:

$$
d_s=sd_c
$$

For a canonical pullback of 52.8 pixels at scale 0.9:

$$
d_s=0.9\times52.8=47.52
$$

Areas scale quadratically:

$$
A_s=s^2A_c
$$

Because time remains unchanged, velocities and accelerations scale linearly:

$$
\mathbf{v}_s=s\mathbf{v}_c
$$

$$
\mathbf{a}_s=s\mathbf{a}_c
$$

Canonical normalization avoids maintaining separate launch models for every camera zoom level.

## 8. Adaptive optimization

A launch action is represented by:

$$
\mathbf{a}=(d,\theta)
$$

Where $d$ is pullback distance and $\theta$ is launch angle.

The observed quality of an attempt is ranked lexicographically:

$$
Q(\mathbf{a})
=
(n_{\text{stars}},S,-n_{\text{birds}})
$$

This prioritizes star count, followed by score and bird conservation.

Adaptive search balances two competing objectives:

**Exploitation:** refine previously successful launch parameters.

**Exploration:** investigate different regions of the action space.

A normalized distance between two launch actions is:

$$
D(\mathbf{a}_1,\mathbf{a}_2)
=
\sqrt{
\left(\frac{d_1-d_2}{s_d}\right)^2
+
\left(\frac{\theta_1-\theta_2}{s_\theta}\right)^2
}
$$

The normalization factors account for the different units and sensitivities of distance and angle.

## 9. Launch saturation

The slingshot does not necessarily produce increasing projectile speed indefinitely.

For an unsaturated velocity prediction $\mathbf{u}$:

$$
\mathbf{v}=
\begin{cases}
\mathbf{u}, & \|\mathbf{u}\|\leq v_{\max}\\
v_{\max}\dfrac{\mathbf{u}}{\|\mathbf{u}\|},
& \|\mathbf{u}\|>v_{\max}
\end{cases}
$$

Beyond the saturation region, different pullback distances may produce nearly identical trajectories.

Trajectory equivalence can be approximated using initial position and velocity differences:

$$
\|\mathbf{x}_1-\mathbf{x}_2\|
\leq \epsilon_x
$$

$$
\|\mathbf{v}_1-\mathbf{v}_2\|
\leq \epsilon_v
$$

Rejecting equivalent trajectories reduces redundant exploration.

## 10. Rigid-body dynamics

A rigid body's dynamic state can be represented as:

$$
\mathbf{s}
=
(\mathbf{x},\mathbf{v},\theta,\omega)
$$

Where:

- $\mathbf{x}$ is position.
- $\mathbf{v}$ is linear velocity.
- $\theta$ is orientation.
- $\omega$ is angular velocity.

Unlike projectile-only simulation, rigid-body dynamics accounts for both translation and rotation of interacting objects.

## 11. Linear motion

Newton's second law is:

$$
\mathbf{F}=m\mathbf{a}
$$

Linear momentum is:

$$
\mathbf{p}=m\mathbf{v}
$$

Linear kinetic energy is:

$$
E_k=\frac{1}{2}m\|\mathbf{v}\|^2
$$

Under constant acceleration:

$$
\mathbf{x}_{t+\Delta t}
=
\mathbf{x}_t
+
\mathbf{v}_t\Delta t
+
\frac{1}{2}\mathbf{a}\Delta t^2
$$

$$
\mathbf{v}_{t+\Delta t}
=
\mathbf{v}_t+\mathbf{a}\Delta t
$$

YEET uses upward-positive physical coordinates.

The calibrated gravitational acceleration is:

$$
\mathbf{g}=(0,-233.456866)
$$

Gravity is expressed in canonical pixels per second squared.

## 12. Angular motion

Angular velocity describes the rate of orientation change.

$$
\omega=\frac{d\theta}{dt}
$$

Angular momentum is:

$$
L=I\omega
$$

Rotational kinetic energy is:

$$
E_r=\frac{1}{2}I\omega^2
$$

The total kinetic energy of a rigid body is:

$$
E=
\frac{1}{2}m\|\mathbf{v}\|^2
+
\frac{1}{2}I\omega^2
$$

In the absence of torque:

$$
\theta_{t+\Delta t}
=
\theta_t+\omega_t\Delta t
$$

## 13. Moment of inertia

Moment of inertia describes resistance to angular acceleration.

For a uniform solid disk:

$$
I_{\text{circle}}
=
\frac{1}{2}mr^2
$$

For a uniform rectangle:

$$
I_{\text{rectangle}}
=
\frac{m(w^2+h^2)}{12}
$$

Static bodies have zero inverse mass and inverse inertia.

They participate in collisions without being displaced by impulses.

## 14. Two-dimensional cross product

For two planar vectors:

$$
\mathbf{a}\times\mathbf{b}
=
a_xb_y-a_yb_x
$$

The result represents the perpendicular component of the corresponding three-dimensional cross product.

For angular velocity $\omega$ and offset $\mathbf{r}$:

$$
\boldsymbol{\omega}\times\mathbf{r}
=
(-\omega r_y,\omega r_x)
$$

The velocity at an arbitrary contact point becomes:

$$
\mathbf{v}_c
=
\mathbf{v}
+
\boldsymbol{\omega}\times\mathbf{r}
$$

A rotating body's contact-point velocity may differ considerably from its center-of-mass velocity.

## 15. Impulses

An impulse is the integral of force over a collision interval.

$$
\mathbf{J}
=
\int \mathbf{F}\,dt
$$

Impulse changes linear momentum:

$$
\mathbf{p}'=\mathbf{p}+\mathbf{J}
$$

The updated linear velocity is:

$$
\mathbf{v}'
=
\mathbf{v}+\frac{\mathbf{J}}{m}
$$

An off-center impulse also changes angular velocity:

$$
\omega'
=
\omega+
\frac{\mathbf{r}\times\mathbf{J}}{I}
$$

A central impulse produces translation without rotation.

An off-center impulse can produce both.

## 16. Coefficient of restitution

Restitution describes the amount of relative normal velocity restored after a collision.

$$
e=
-\frac{
v_{n,\text{after}}
}{
v_{n,\text{before}}
}
$$

- $e=0$: perfectly inelastic normal collision.
- $0<e<1$: partially elastic collision.
- $e=1$: perfectly elastic normal collision.

YEET combines restitution coefficients using:

$$
e=\min(e_A,e_B)
$$

Restitution is suppressed during low-speed contacts to reduce perpetual bouncing.

## 17. Collision impulse derivation

Let the collision normal point from body A toward body B.

The relative contact-point velocity is:

$$
\mathbf{v}_{\text{rel}}
=
\mathbf{v}_{c,B}-\mathbf{v}_{c,A}
$$

The normal component is:

$$
v_n=
\mathbf{v}_{\text{rel}}\cdot\mathbf{n}
$$

A negative value indicates approaching bodies.

The effective inverse mass along the collision normal is:

$$
K_n=
m_A^{-1}+m_B^{-1}
+
\frac{(\mathbf{r}_A\times\mathbf{n})^2}{I_A}
+
\frac{(\mathbf{r}_B\times\mathbf{n})^2}{I_B}
$$

The normal impulse magnitude is:

$$
j_n=
-\frac{(1+e)v_n}{K_n}
$$

The resulting impulse is:

$$
\mathbf{J}_n=j_n\mathbf{n}
$$

Body A receives the negative impulse and body B receives the positive impulse.

Separating contacts do not require an additional collision impulse.

## 18. Coulomb friction

Friction opposes relative tangential motion at the contact point.

For tangent direction $\mathbf{t}$, the unconstrained friction impulse is:

$$
j_t^*
=
-\frac{
\mathbf{v}_{\text{rel}}\cdot\mathbf{t}
}{
K_t
}
$$

Where $K_t$ is the effective inverse mass along the tangent.

The Coulomb friction constraint is:

$$
|j_t|\leq\mu j_n
$$

YEET combines friction coefficients geometrically:

$$
\mu=\sqrt{\mu_A\mu_B}
$$

The applied tangential impulse is:

$$
j_t=
\operatorname{clamp}
(j_t^*,-\mu j_n,\mu j_n)
$$

Friction is essential for rolling objects, sliding blocks and structural stability.

## 19. Penetration correction

Discrete collision detection may leave objects overlapping.

Let:

- $p$ represent penetration depth.
- $\delta$ represent permitted penetration slop.
- $\beta$ represent correction percentage.

The correction vector is:

$$
\mathbf{c}
=
\frac{
\beta\max(p-\delta,0)
}{
m_A^{-1}+m_B^{-1}
}
\mathbf{n}
$$

The corrected positions are:

$$
\mathbf{x}_A'
=
\mathbf{x}_A-m_A^{-1}\mathbf{c}
$$

$$
\mathbf{x}_B'
=
\mathbf{x}_B+m_B^{-1}\mathbf{c}
$$

This distributes positional correction according to inverse mass.

It is a numerical stabilization technique rather than a physical impulse.

## 20. Circle-circle collision detection

For circles with centers $\mathbf{x}_A$ and $\mathbf{x}_B$:

$$
d=\|\mathbf{x}_B-\mathbf{x}_A\|
$$

A collision occurs when:

$$
d\leq r_A+r_B
$$

Penetration depth is:

$$
p=r_A+r_B-d
$$

The normal is:

$$
\mathbf{n}
=
\frac{\mathbf{x}_B-\mathbf{x}_A}{d}
$$

Coincident centers require a deterministic fallback normal.

## 21. Oriented rectangles

A rectangle rotated by angle $\theta$ has local axes:

$$
\mathbf{u}
=
(\cos\theta,\sin\theta)
$$

$$
\mathbf{v}
=
(-\sin\theta,\cos\theta)
$$

A local point $(a,b)$ is transformed into world space using:

$$
\mathbf{p}
=
\mathbf{x}+a\mathbf{u}+b\mathbf{v}
$$

The inverse transformation is:

$$
a=
(\mathbf{p}-\mathbf{x})\cdot\mathbf{u}
$$

$$
b=
(\mathbf{p}-\mathbf{x})\cdot\mathbf{v}
$$

These transformations allow collision calculations to be performed in simpler local coordinate systems.

## 22. Circle-rectangle collisions

Transform the circle center into the local coordinate system of the rectangle.

For rectangle half-extents $h_x$ and $h_y$:

$$
q_x=
\operatorname{clamp}(c_x,-h_x,h_x)
$$

$$
q_y=
\operatorname{clamp}(c_y,-h_y,h_y)
$$

The distance between the circle center and the closest rectangle point is:

$$
d=\|\mathbf{q}-\mathbf{c}\|
$$

An external circle intersects the rectangle when:

$$
d\leq r
$$

The penetration depth is:

$$
p=r-d
$$

When the circle center is inside the rectangle, the closest face must be determined separately.

In that case, penetration includes the radius and the distance required to reach the nearest face.

## 23. Separating Axis Theorem

Two convex polygons are disjoint if an axis exists along which their projections do not overlap.

The projection interval of polygon A onto unit axis $\mathbf{n}$ is:

$$
P(A,\mathbf{n})
=
\left[
\min_i(\mathbf{a}_i\cdot\mathbf{n}),
\max_i(\mathbf{a}_i\cdot\mathbf{n})
\right]
$$

For intervals $[a_{\min},a_{\max}]$ and $[b_{\min},b_{\max}]$, separation occurs when:

$$
a_{\max}<b_{\min}
$$

or:

$$
b_{\max}<a_{\min}
$$

If the projections overlap, the candidate translation depth is:

$$
p=
\min
\left(
a_{\max}-b_{\min},
b_{\max}-a_{\min}
\right)
$$

This formulation also handles interval containment.

For oriented rectangles, only four candidate axes are required.

The axis with the smallest separation depth determines the minimum translation direction.

## 24. Contact manifolds

A contact manifold represents one or more contact points between colliding objects.

Circle collisions generally require a single contact point.

Rectangular face contacts benefit from two contact points because they better represent resistance to rotation.

YEET constructs approximate manifolds using polygon intersection and extreme tangential projection points.

This is less precise than a full reference-face and incident-face clipping implementation.

## 25. Broad-phase collision detection

For $n$ bodies, the total number of possible collision pairs is:

$$
N_{\text{pairs}}
=
\frac{n(n-1)}{2}
$$

Brute-force enumeration has quadratic complexity:

$$
T(n)=O(n^2)
$$

Sweep-and-prune sorts bounding intervals and maintains an active collection of potentially overlapping bodies.

Its approximate complexity is:

$$
T(n)=O(n\log n+k)
$$

Where $k$ represents active-set pair examinations.

The worst-case complexity remains quadratic for densely overlapping scenes.

The broad phase must preserve every potentially valid narrow-phase collision.

## 26. Terrain simulation

Terrain segments are represented as static oriented rectangular colliders.

For endpoints $\mathbf{a}$ and $\mathbf{b}$, the segment tangent is:

$$
\mathbf{t}
=
\frac{
\mathbf{b}-\mathbf{a}
}{
\|\mathbf{b}-\mathbf{a}\|
}
$$

The upward-facing normal is:

$$
\mathbf{n}=(-t_y,t_x)
$$

For terrain thickness $h$, the collider center is:

$$
\mathbf{x}
=
\frac{\mathbf{a}+\mathbf{b}}{2}
-
\frac{h}{2}\mathbf{n}
$$

This aligns the upper face of the collider with the original terrain segment.

Adjacent terrain segments may introduce artificial collision discontinuities.

## 27. Rolling motion

For ideal rolling without slipping:

$$
v=r|\omega|
$$

The acceleration of a rolling body on an inclined surface is:

$$
a=
\frac{
g\sin\theta
}{
1+\frac{I}{mr^2}
}
$$

For a uniform solid disk:

$$
I=\frac{1}{2}mr^2
$$

Therefore:

$$
a=\frac{2}{3}g\sin\theta
$$

YEET obtains rolling behavior through friction and contact impulses rather than directly enforcing this theoretical acceleration.

## 28. Fixed-timestep simulation

A fixed timestep provides consistent numerical integration.

The current simulation timestep is:

$$
\Delta t=\frac{1}{120}\ \text{s}
$$

A projectile moving at 540 pixels per second travels:

$$
d=v\Delta t=4.5\ \text{px}
$$

Thin colliders may require smaller timesteps to reduce tunneling.

An approximate motion bound includes translation, gravity and rotation:

$$
d_{\max}
\approx
\|\mathbf{v}\|\Delta t
+
\frac{1}{2}g\Delta t^2
+
|\omega|r\Delta t
$$

The requested substep count is:

$$
n=
\max
\left(
1,
\left\lceil
\frac{d_{\max}}{\alpha h_{\min}}
\right\rceil
\right)
$$

Where $\alpha$ is the permitted travel fraction and $h_{\min}$ is the smallest collider dimension.

The resulting substep duration is:

$$
\Delta t_{\text{sub}}
=
\frac{\Delta t}{n}
$$

The implementation caps the substep count at 32.

Adaptive substeps reduce tunneling risk but do not guarantee continuous collision detection.

## 29. Sequential impulse solving

A body may participate in multiple simultaneous contacts.

Resolving one collision can modify the velocities involved in another collision.

Sequential impulse solving repeatedly processes the contact system.

Current configuration:

| Parameter | Value |
|---|---:|
| Base frequency | 120 Hz |
| Velocity iterations | 8 |
| Position iterations | 2 |
| Maximum substeps | 32 |
| Travel fraction | 0.25 |
| Penetration slop | 0.05 px |
| Correction percentage | 0.8 |

The solver does not yet implement accumulated impulses, warm starting or sleeping.

## 30. Mechanical energy

Gravitational potential energy is:

$$
E_p=mgy
$$

Total mechanical energy is:

$$
E=
\sum_i
\left(
\frac{1}{2}m_i\|\mathbf{v}_i\|^2
+
\frac{1}{2}I_i\omega_i^2
+
m_igy_i
\right)
$$

An ideal closed system with elastic collisions and no friction conserves mechanical energy.

Friction and inelastic collisions dissipate mechanical energy.

Numerical penetration correction can also alter measured energy.

Energy measurements are therefore useful diagnostics rather than complete proofs of simulator correctness.

## 31. Dynamic damage

Collision events contain approach speed, normal impulse, friction impulse and dissipated energy.

The existing damage model uses approximate incoming impact energy:

$$
E_{\text{impact}}
=
\frac{1}{2}m_{\text{source}}v_n^2
$$

For a more general two-body translational collision, reduced mass is:

$$
\mu_m=
\frac{m_Am_B}{m_A+m_B}
$$

The corresponding relative kinetic energy is:

$$
E_{\text{relative}}
=
\frac{1}{2}\mu_m v_n^2
$$

The current implementation reuses the original scalar damage models rather than implementing a fully calibrated fracture model.

Current damage-filter thresholds:

| Parameter | Value |
|---|---:|
| Minimum approach speed | 40 px/s |
| Minimum normal impulse | 10 |

These provisional thresholds prevent ordinary resting contacts from being interpreted as destructive impacts.

## 32. Baseline simulation

Errors in visual reconstruction can cause a simulated structure to collapse without any projectile.

Let $D_0$ represent destruction during a no-shot simulation.

Let $D_a$ represent destruction after action $a$.

The additional destruction attributed to the shot is:

$$
D_{\text{additional}}
=
D_a\setminus D_0
$$

The current planner disables dynamic weighting when spontaneous baseline destruction is detected.

A stable baseline does not guarantee that the reconstructed scene accurately represents the actual game.

## 33. Dynamic strategic utility

The dynamic destruction reward is:

$$
R_d=5000N_p+500N_b
$$

Where $N_p$ is eliminated pigs and $N_b$ is destroyed blocks.

The strategic utility is:

$$
U_d=
R_d
+
10000\mathbb{1}_{\text{complete}}
-
25t_f
$$

The combined analytical and dynamic utility is:

$$
U=
(1-w)U_a+wU_d
$$

The current experimental weight is:

$$
w=0.7
$$

This produces:

$$
U=0.3U_a+0.7U_d
$$

The weighting is disabled when internal reliability checks fail.

These utility functions are strategic heuristics, not exact Angry Birds scoring functions.

## 34. State-dependent action memory

A failed action should influence future decisions.

However, an action that fails in one world state may succeed after structural changes.

A future state-dependent action memory could represent previous experiences as:

$$
(s_t,a_t,r_t,s_{t+1})
$$

Where $r_t$ represents the observed outcome or reward.

This would allow the planner to avoid repeating ineffective trajectories in nearly unchanged scenes while preserving useful actions in substantially different scenes.

This functionality is not yet implemented.

## 35. Experimental validation

A physics-based gameplay agent requires several levels of validation:

1. Mathematical unit tests.
2. Collision geometry tests.
3. Synthetic simulation experiments.
4. Performance benchmarks.
5. Live prediction comparisons.
6. Autonomous gameplay experiments.

Day 05 demonstrated one successful live dynamic prediction of level completion.

Further independent experiments are required to determine general prediction accuracy and improvements in three-star success rates.