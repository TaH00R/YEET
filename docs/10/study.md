# Ability Prediction, Numerical Optimization and Control

## 1. Projectile Motion

Under constant gravitational acceleration:

$$
x(t)=x_0+v_xt
$$

$$
y(t)=y_0+v_yt-\frac{1}{2}gt^2
$$

Velocity evolves according to:

$$
\mathbf{v}(t)=
\begin{bmatrix}
v_x\\
v_y-gt
\end{bmatrix}
$$

YEET uses an upward-positive coordinate system for
projectile motion and converts screen observations
before physical evaluation.

## 2. Piecewise Trajectories

An ability activation introduces a transition between
different trajectory segments.

Let the activation time be $t_a$.

The activation position is:

$$
\mathbf{p}_a=\mathbf{p}(t_a)
$$

The subsequent trajectory can be represented as:

$$
\mathbf{p}_2(t)=
\mathbf{p}_a+
\mathbf{v}_a'(t-t_a)+
\frac{1}{2}\mathbf{a}(t-t_a)^2
$$

Position continuity requires:

$$
\mathbf{p}_1(t_a)=\mathbf{p}_2(t_a)
$$

Velocity may change discontinuously upon activation.

## 3. Velocity Amplification

Acceleration abilities are approximated by multiplying
the instantaneous velocity vector by a positive factor.

$$
\mathbf{v}'=k\mathbf{v}
$$

Where $k>1$.

For constant mass, kinetic energy scales quadratically:

$$
E_k' = k^2 E_k
$$

This explains why velocity amplification may increase
both reachability and estimated impact effectiveness.

## 4. Projectile Branching

Multiple trajectories may originate at the same activation
position with different velocity vectors.

A two-dimensional rotation is represented by:

$$
R(\theta)=
\begin{bmatrix}
\cos\theta & -\sin\theta\\
\sin\theta & \cos\theta
\end{bmatrix}
$$

Branch velocities are approximated by:

$$
\mathbf{v}_i=R(\theta_i)\mathbf{v}
$$

For three branches:

$$
\theta_i\in\{-\theta,0,\theta\}
$$

YEET evaluates each branch independently.

Estimated destruction outcomes are combined using
set operations to avoid duplicate rewards.

## 5. Target-Directed Velocity

Given activation position $\mathbf{p}$ and target
position $\mathbf{q}$:

$$
\mathbf{d}=\mathbf{q}-\mathbf{p}
$$

The normalized target direction is:

$$
\hat{\mathbf{d}}=
\frac{\mathbf{d}}{\|\mathbf{d}\|}
$$

The redirected velocity is approximated as:

$$
\mathbf{v}'=
k\|\mathbf{v}\|\hat{\mathbf{d}}
$$

Gravity continues to affect the subsequent trajectory.

This is a directional approximation rather than a
guarantee that the projectile reaches the target.

## 6. Collision Ordering

An ability prediction is invalid when an earlier collision
terminates the ordinary trajectory.

Let $t_c$ denote the earliest collision time.

A feasible activation must satisfy:

$$
t_a < t_c
$$

With a conservative timing margin $\epsilon$:

$$
t_a \leq t_c-\epsilon
$$

Ground contact and other termination events impose
additional activation constraints.

## 7. Size-Based Mass Estimation

In a two-dimensional approximation, object area is
proportional to squared radius:

$$
A=\pi r^2
$$

Relative mass is estimated using:

$$
m=m_{\mathrm{ref}}
\left(\frac{r}{r_{\mathrm{ref}}}\right)^2
d_s
$$

Where:

- $m_{\mathrm{ref}}$ is the reference mass.
- $r_{\mathrm{ref}}$ is the reference radius.
- $r$ is the observed projectile radius.
- $d_s$ is an optional species density multiplier.

Mass estimates are bounded to reduce extreme errors.

Observed radius depends on camera scale, making
normalization necessary for reliable calibration.

## 8. Kinetic Energy and Momentum

Kinetic energy is calculated using:

$$
E_k=\frac{1}{2}mv^2
$$

Momentum is represented by:

$$
\mathbf{p}=m\mathbf{v}
$$

The existing impact model estimates energy transfer
between projectile and target.

Increasing mass or speed may increase potential impact
damage, subject to target mass and material resistance.

## 9. Material Resistance

A simplified resistance threshold can be expressed as:

$$
R=E_{\mathrm{ref}}\sigma
\frac{A}{A_{\mathrm{ref}}}
$$

Where:

- $E_{\mathrm{ref}}$ is a reference damage threshold.
- $\sigma$ is material strength or pig resistance.
- $A$ is target area.
- $A_{\mathrm{ref}}$ is reference area.

The estimated damage ratio is:

$$
\rho=\frac{D}{R}
$$

where $D$ denotes predicted damage.

These thresholds are model parameters rather than
experimentally established game constants.

## 10. Radial Influence

An area effect can be represented using a radial
falloff function:

$$
w(d)=\max\left(0,1-\frac{d}{r}\right)
$$

Where:

- $d$ is distance from the effect center to the target.
- $r$ is the effect radius.

Influence ranges from zero to one.

It quantifies spatial proximity rather than confirmed
damage or elimination.

## 11. Bounded Area Damage Allocation

Let $B$ denote an experimental damage budget.

For targets with influences $w_1,\ldots,w_n$, allocated
damage is estimated as:

$$
D_i=B\frac{w_i}
{\max(1,\sum_jw_j)}
$$

This ensures:

$$
\sum_iD_i\leq B
$$

Fractional target credit is calculated using:

$$
C_i=\min\left(1,\frac{D_i}{R_i}\right)
$$

This prevents individual targets from generating
unbounded utility.

Area credit remains separate from confirmed destruction.

## 12. Numerical Optimization

The ability timing problem can be formulated as:

$$
t_a^*=\arg\max_{t_a\in T}U(t_a)
$$

Where $T$ represents feasible activation times.

YEET uses a coarse-to-fine numerical search:

1. Sample the feasible activation interval.
2. Evaluate candidate trajectories.
3. Identify the strongest sampled region.
4. Refine the search within that region.
5. Compare the result with ordinary flight.

This approach limits computation but does not guarantee
a globally optimal activation time.

## 13. Joint Launch and Ability Search

A more general optimization problem includes pullback
distance, launch angle and activation time:

$$
(d^*,\theta^*,t_a^*)=
\arg\max_{d,\theta,t_a}U(d,\theta,t_a)
$$

Ordinary shortlist optimization may fail to discover
trajectories that require an active ability.

A bounded exploration grid expands the search space
by considering additional combinations of launch
angle and pullback distance.

## 14. Reward and Utility

The existing evaluation model combines predicted
destruction, structural collapse, level completion
and flight duration.

A simplified utility function is:

$$
U=
R_{\mathrm{direct}}+
R_{\mathrm{area}}+
B_{\mathrm{completion}}-
\lambda T
$$

Where:

- $R_{\mathrm{direct}}$ is predicted direct reward.
- $R_{\mathrm{area}}$ is experimental area credit.
- $B_{\mathrm{completion}}$ is the completion bonus.
- $\lambda$ is the flight-time penalty weight.
- $T$ is estimated flight duration.

Area credit alone does not establish level completion.

## 15. Monotonic Timing

Real-time control requires timestamps unaffected by
wall-clock adjustments.

Let $t_r$ represent the recorded release timestamp.

The desired activation timestamp is:

$$
t_{\mathrm{due}}=t_r+t_a
$$

Release timestamp uncertainty is estimated from
the recorded input operation interval.

$$
u_r=\frac{t_{\mathrm{end}}-t_{\mathrm{start}}}{2}
$$

Activation deadlines must account for timing uncertainty,
observation freshness and collision constraints.

## 16. One-Shot Control Policies

An activation controller must distinguish between:

- Waiting.
- Authorized activation.
- Cancellation.
- Consumed activation.

Authorization must not be repeated after consumption.

Cancellation prevents stale or unsafe requests from
resuming unexpectedly.

This property supports idempotent event handling.

## 17. Closed-Loop Control

Open-loop execution relies entirely on a previously
computed prediction.

Closed-loop execution incorporates new observations
before issuing subsequent actions.

For an autonomous gameplay agent, the intended
control cycle is:

Observe → Estimate → Plan → Execute → Verify → Update.

The next integration phase connects these components
using real gameplay observations and post-shot feedback.