# Study Notes

## Overview

Today's topics were primarily related to collision optimization, classical mechanics, structural stability and decision-making.

The objective was to understand enough physics to approximate the consequences of a shot without implementing an entire rigid-body physics engine.

## 1. Continuous collision detection

Discrete collision detection checks for intersections at individual simulation time steps.

A sufficiently fast object may pass through a thin obstacle between two consecutive steps. This problem is known as tunneling.

Continuous collision detection instead determines whether an intersection occurs anywhere within a continuous time interval.

For an analytical projectile trajectory:

$$
x(t)=x_0+v_xt
$$

$$
y(t)=y_0+v_yt-\frac{1}{2}gt^2
$$

The horizontal component is linear, while the vertical component is quadratic.

Collision against an axis-aligned bounding box can therefore be calculated using horizontal time intervals and vertical quadratic boundary intersections.

### Broad phase and narrow phase

The broad phase attempts to reject impossible collisions using inexpensive calculations.

The narrow phase computes the actual collision using more precise mathematics.

An effective broad phase reduces the number of expensive narrow-phase calculations without rejecting genuine collisions.

### Bounding-box expansion

A finite-radius projectile can be approximately modeled as a point moving against expanded obstacle bounding boxes.

The box is expanded by the projectile radius along both coordinate axes.

This is conservative near rectangle corners compared with exact circular collision geometry.

### Time-window pruning

The horizontal projectile trajectory determines the interval during which the projectile can overlap an obstacle horizontally.

The vertical trajectory only needs to be examined within this interval.

For a quadratic vertical trajectory, its minimum and maximum values within the interval can be determined by evaluating the endpoints and the apex, if the apex lies inside the interval.

If this vertical range does not overlap the obstacle, the expensive narrow-phase collision calculation can be skipped.

### Prepared collision scenes

Repeatedly expanding the same obstacle geometry during trajectory search is unnecessary.

Precomputing expanded bounding boxes allows the resulting immutable collision scene to be reused across many candidate trajectories.

## 2. Coarse-to-fine search

The trajectory search explores a two-dimensional control space consisting of pullback distance and angle.

Exhaustively evaluating every control combination at high precision would be expensive.

Coarse-to-fine search instead:

1. Samples the control space using a relatively large step.
2. Ranks the initial candidates.
3. Retains a diverse set of promising candidates.
4. Refines the search around those candidates.
5. Repeats using progressively smaller steps.

This approximates continuous optimization without requiring derivatives.

### Beam search

Beam search retains a limited number of promising candidates at each refinement stage.

Beam width controls the trade-off between search coverage and computational cost.

A narrow beam is faster but may discard useful regions of the search space.

### Candidate diversity

Keeping several nearly identical candidates wastes search capacity.

Minimum separation between selected candidates helps preserve different launch angles and pullback distances.

### Limitations

Coarse-to-fine beam search does not guarantee a globally optimal solution.

It may miss narrow feasible regions or strategically valuable trajectories that initially appear less accurate.

## 3. Density and mass

For a physical three-dimensional object:

$$
m=\rho V
$$

Where mass is the product of density and volume.

YEET uses a two-dimensional approximation based on bounding-box area:

$$
m=\rho\frac{A}{A_{\mathrm{ref}}}
$$

This produces normalized masses rather than actual masses in kilograms.

Material density allows objects of identical size to exhibit different collision behavior.

For example, stone is assigned a greater normalized density than wood or ice.

## 4. Momentum

Linear momentum is defined as:

$$
p=mv
$$

For an isolated collision, total momentum is conserved.

For two colliding bodies:

$$
m_1u_1+m_2u_2=m_1v_1+m_2v_2
$$

Where:

- $m_1,m_2$ are the masses.
- $u_1,u_2$ are the initial velocities.
- $v_1,v_2$ are the final velocities.

Momentum conservation provides one of the equations required to calculate the collision response.

## 5. Kinetic energy

The kinetic energy of a moving object is:

$$
E_k=\frac{1}{2}mv^2
$$

Kinetic energy increases linearly with mass and quadratically with velocity.

Doubling the impact speed produces four times the kinetic energy.

However, not all incoming energy is available to cause damage.

Some energy remains as post-collision kinetic energy.

## 6. Coefficient of restitution

Restitution describes the relative separation speed following a collision compared with the relative approach speed.

$$
e=\frac{v_2-v_1}{u_1-u_2}
$$

For the simplified collision model:

- $e=0$: perfectly inelastic normal collision.
- $e=1$: perfectly elastic normal collision.
- Intermediate values represent partially inelastic collisions.

YEET assigns different restitution values to different target materials.

## 7. Impulse

Impulse represents the change in momentum during an interaction.

$$
J=\Delta p
$$

For a one-dimensional collision against a stationary target:

$$
J=\frac{(1+e)u_1}
{\frac{1}{m_1}+\frac{1}{m_2}}
$$

The post-collision velocities are:

$$
v_1=u_1-\frac{J}{m_1}
$$

$$
v_2=\frac{J}{m_2}
$$

These equations combine conservation of momentum with the coefficient of restitution.

YEET currently approximates the impact as a one-dimensional head-on collision.

## 8. Energy dissipation and damage

The energy dissipated during an inelastic collision is the difference between the total incoming and outgoing kinetic energies.

$$
E_d=E_{\mathrm{before}}-E_{\mathrm{after}}
$$

For a one-dimensional collision with a stationary target, this can also be written as:

$$
E_d=
\frac{1}{2}
\frac{m_1m_2}{m_1+m_2}
(1-e^2)u_1^2
$$

YEET estimates effective damage energy using an efficiency coefficient:

$$
E_{\mathrm{damage}}=\eta E_d
$$

The predicted damage ratio is:

$$
D=\frac{E_{\mathrm{damage}}}{E_{\mathrm{resistance}}}
$$

An object is predicted to break when $D\geq1$.

This is a heuristic damage model.

Actual destruction may depend on impact direction, contact geometry, stress, previous damage and material deformation.

## 9. Graph theory and structural supports

A structure can be represented as a directed graph:

$$
G=(V,E)
$$

Vertices represent physical entities.

Directed edges represent support relationships from lower objects to upper objects.

Grounded entities act as roots.

Breadth-first search identifies entities that remain connected to the ground.

Removing a vertex and repeating the reachability analysis reveals which previously supported entities become disconnected.

### Redundant supports

An object may be supported by multiple blocks.

Removing one support does not necessarily disconnect the object from the ground.

This makes graph reachability useful for determining structural redundancy.

### Complexity

With pairwise entity comparisons, support graph construction requires approximately quadratic work.

Breadth-first reachability analysis requires:

$$
O(V+E)
$$

Repeating the analysis for every possible block removal increases the total structural ranking cost.

### Limitation

Connectivity does not imply physical stability.

A platform can remain connected to a pillar while being physically unable to balance on it.

## 10. Center of mass

For multiple objects, the combined center of mass is the mass-weighted average of their positions.

$$
x_{\mathrm{COM}}=
\frac{\sum_i m_ix_i}{\sum_i m_i}
$$

Likewise:

$$
y_{\mathrm{COM}}=
\frac{\sum_i m_iy_i}{\sum_i m_i}
$$

A heavier object contributes more strongly to the combined center of mass.

For a uniform rectangular block, the geometric center approximates the center of mass.

## 11. Static structural stability

An object supported against gravity is statically stable under the simplified rigid-contact model when the vertical projection of its center of mass lies within the available support region.

$$
x_{\min}\leq x_{\mathrm{COM}}\leq x_{\max}
$$

If the center of mass lies outside this region, gravity produces a moment that tends to rotate the object around a support boundary.

This explains why removing one of two supporting pillars can cause a platform to topple even when the remaining pillar still touches it.

The condition assumes sufficient support strength and ignores dynamic disturbances and frictional complications.

## 12. Torque and moments

Torque measures the rotational effect of a force.

In vector form:

$$
\boldsymbol{\tau}=\mathbf{r}\times\mathbf{F}
$$

For a downward gravitational force, the torque magnitude around a horizontal support position can be expressed as:

$$
|\tau|=mg|x-x_{\mathrm{pivot}}|
$$

Increasing the mass or horizontal distance from the pivot increases the magnitude of the gravitational moment.

YEET does not currently integrate rotational dynamics. It uses moment equilibrium to approximate static stability and detect potential toppling.

## 13. Static equilibrium

A body in static equilibrium satisfies both force and torque equilibrium.

$$
\sum F=0
$$

$$
\sum\tau=0
$$

For a platform supported at horizontal positions $a$ and $b$, carrying a total mass $M$ with center of mass $x$:

$$
R_a+R_b=Mg
$$

Taking moments around the left support:

$$
R_b(b-a)=Mg(x-a)
$$

Therefore:

$$
R_a=Mg\frac{b-x}{b-a}
$$

$$
R_b=Mg\frac{x-a}{b-a}
$$

The support nearer the combined center of mass generally carries a greater reaction force.

YEET represents reaction forces using equivalent normalized masses, since the common gravitational factor cancels.

## 14. Structural load propagation

Objects resting on a platform contribute their own weight to the platform's total load.

The platform then transfers its combined load to its supporting objects.

By processing objects from top to bottom, the algorithm propagates loads through the support graph.

Each applied load stores:

- Equivalent normalized mass.
- Horizontal application position.
- Mass moment.

The mass moment is:

$$
Q=mx
$$

The combined center of mass becomes:

$$
x_{\mathrm{COM}}=\frac{\sum Q}{\sum m}
$$

This avoids double-counting the mass of objects supported by multiple pillars.

For structures with several contacts, the exact reaction distribution may be statically indeterminate.

YEET selects an approximate deterministic distribution rather than solving material deformation and contact stiffness.

## 15. Cascading structural failure

Removing a structural component may create instability elsewhere in the structure.

This produces a sequence of cascading failures.

The simplified algorithm:

1. Removes directly destroyed objects.
2. Recalculates structural stability.
3. Identifies newly unstable entities.
4. Removes their contribution to static support.
5. Repeats until no further instability is detected.

Each iteration represents a collapse wave.

Baseline instability analysis prevents already unstable entities from incorrectly contributing to the predicted reward of a shot.

A collapse wave is a logical dependency stage, not a measured physical time interval.

## 16. Falling object mechanics

For an object falling vertically from rest under constant gravity:

$$
h=\frac{1}{2}gt^2
$$

Therefore:

$$
t=\sqrt{\frac{2h}{g}}
$$

Impact speed is:

$$
v=\sqrt{2gh}
$$

The corresponding kinetic energy is:

$$
E_k=mgh
$$

Objects with different masses fall at the same speed under the same gravitational acceleration when air resistance is ignored.

Heavier objects carry greater kinetic energy at the same speed.

YEET reuses the calibrated gravity:

$$
g=233.456866\text{ px/s}^2
$$

This gravity value was estimated from observed bird trajectories in the game.

## 17. Secondary collision prediction

For a vertically falling rectangular object, its horizontal position remains constant.

The first potential collision can therefore be determined by finding the nearest horizontally overlapping object underneath it.

The falling distance determines the impact time and velocity.

The existing impact damage model then predicts whether the secondary target is destroyed.

This is much simpler than full rigid-body simulation, but it cannot model rotating debris, simultaneous collisions or moving targets.

## 18. Pig elimination models

Pig variants are assigned provisional physical properties.

| Variant | Density | Resistance | Restitution |
|---|---:|---:|---:|
| Small | 0.8 | 0.65 | 0.20 |
| Medium | 1.0 | 1.00 | 0.20 |
| Large | 1.1 | 1.40 | 0.20 |
| Helmeted | 1.3 | 2.50 | 0.15 |
| King | 1.2 | 3.00 | 0.15 |
| Unknown | 1.0 | 1.00 | 0.20 |

The elimination model compares effective collision damage with a variant-dependent resistance threshold.

Pig elimination occurs when:

$$
D_{\mathrm{pig}}\geq1
$$

The parameters are heuristic priors and will require calibration from gameplay observations.

## 19. Chain reactions

A direct collision may have several indirect consequences.

For example:

```
bird strikes pillar
        |
pillar destroyed
        |
platform loses support
        |
platform falls
        |
platform strikes pig
        |
pig eliminated
```

A strategically valuable shot may therefore target an object that is not itself the primary objective.

The destruction simulator approximates these consequences by repeatedly combining static collapse analysis and secondary impact prediction.

It is important to distinguish falling from destruction and pig instability from pig elimination.

## 20. Utility functions

A utility function assigns a numerical value to the predicted outcome of an action.

YEET's initial strategic utility function is:

$$
U=w_pP+w_bB+w_fF+w_sS+w_cC-w_tT
$$

Where:

- $P$: number of eliminated pigs.
- $B$: number of destroyed blocks.
- $F$: number of fallen but undestroyed blocks.
- $S$: number of fallen but surviving pigs.
- $C$: level-completion indicator.
- $T$: flight duration.
- $w$: configurable evaluation weights.

Reward estimates the physical accomplishments of an action.

Utility incorporates strategic preferences, including completing the level and conserving future birds.

The highest-velocity shot is not necessarily the highest-utility shot.

## 21. Greedy action selection

A greedy agent selects the action with the greatest immediately predicted utility.

$$
a^*=\arg\max_{a\in A}U(s,a)
$$

Where:

- $s$ is the current state.
- $A$ is the generated candidate action set.
- $U(s,a)$ is the predicted utility of an action.

YEET currently uses a greedy physics-based planning strategy.

This provides an interpretable baseline before introducing learned prediction models and multi-step search.

### Limitations

A greedy strategy may prefer a large immediate reward over an action that enables a better future shot.

It does not explicitly reason about the abilities of remaining birds or future level states.

## 22. Deterministic ranking

When multiple actions receive identical utility scores, deterministic tie-breaking ensures reproducible results.

Current ranking priorities:

1. Strategic utility.
2. Predicted pig eliminations.
3. Predicted block destruction.
4. Shorter flight duration.
5. Candidate identifier.

Determinism simplifies debugging, regression testing and benchmark comparisons.

## 23. Model-based artificial intelligence

Model-based agents use an internal representation of how their environment behaves.

Rather than selecting actions solely through learned correlations, the agent predicts their potential consequences using an environment model.

YEET's current model combines:

- Visual world representations.
- Analytical projectile mechanics.
- Continuous collision detection.
- Material damage estimates.
- Structural stability analysis.
- Approximate chain reaction simulation.
- Heuristic utility evaluation.

The resulting agent is currently a model-based planner, not a trained reinforcement learning agent.

Future machine learning components can improve the accuracy of individual predictions and the selection of actions.

## 24. Model calibration

A physically plausible model is not necessarily an accurate representation of the game.

Calibration requires comparing predictions against observed gameplay.

Potential parameters to estimate include:

- Material density