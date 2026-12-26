# Input Quantization, Split Dynamics and Recoverable Autonomy

## 1. Deterministic Launch Error

Repeating a pullback reproduced the same launch error to three
decimal places. Random noise cannot do that, so the residual
was treated as a systematic effect.

Let $s$ be the camera scale, $\mathbf{a}$ the slingshot anchor in
image pixels and $\mathbf{q}$ the canonical pullback. The mouse is
asked to reach:

$$
\mathbf{r}=\mathbf{a}+s
\begin{bmatrix}
-q_x\\
q_y
\end{bmatrix}
$$

`ydotool` accepts integer device positions only. With $D$ mapping
image pixels to device units, the position actually reached is:

$$
\hat{\mathbf{r}}=D^{-1}\left(\operatorname{round}(D(\mathbf{r}))\right)
$$

One device unit spans two logical pixels, or 2.67 image pixels.
The rounding error is bounded by 1.33 px on each axis.

For a pull of length $d$ image pixels, the angular error is up to
approximately:

$$
\Delta\theta\approx\frac{1.33\sqrt{2}}{d}
$$

At $d=43$ px this is 2.5 degrees.

## 2. Planning over Deliverable Actions

The launch and position models are wrapped so that every
prediction uses the delivered pullback:

$$
\hat{\mathbf{v}}(\mathbf{q})=\mathbf{v}(\hat{\mathbf{q}})
$$

The search therefore ranks shots the input device can produce.
Two pullbacks that round to the same device position have an
identical predicted trajectory, so retry memory recognizes them
as the same shot.

## 3. Measuring Flight from Smoke Trails

The game leaves a dotted trail behind each bird. The trail
survives until the next launch and appears in the post-shot frame.

For known gravity $g$, a trail through $(x_0,y_0)$ satisfies:

$$
y=y_0+\frac{v_y}{v_x}(x-x_0)-\frac{g}{2v_x^2}(x-x_0)^2
$$

Shape alone determines the velocity, so trail measurements do not
depend on capture timing.

## 4. Split Dynamics

Two hypotheses were compared for the outer birds.

Constant angle:

$$
\mathbf{v}_\pm=R(\pm\alpha)\mathbf{v}
$$

Constant perpendicular impulse:

$$
\mathbf{v}_\pm=\mathbf{v}\pm k\,\hat{\mathbf{n}}
$$

A constant impulse predicts a wider apparent angle for slower
birds:

$$
\alpha\approx\arctan\frac{k}{\lVert\mathbf{v}\rVert}
$$

Observed angles were near 12 degrees at 390 px/s and near 18
degrees at 270 px/s, which supports the impulse model.

The outer birds also appear already separated:

$$
\mathbf{p}_\pm=\mathbf{p}\pm o\,\hat{\mathbf{n}}
$$

Fitting without this offset moved the apparent split point about
31 px behind the observed smoke puff.

## 5. Dash Dynamics

The dash keeps the flight direction and replaces the speed:

$$
\mathbf{v}'=v_d\,\frac{\mathbf{v}}{\lVert\mathbf{v}\rVert}
$$

with $v_d\approx690$ px/s. A fixed ratio would under-predict late
taps, when the bird has slowed near the top of its arc.

## 6. Split Launch Search

A launch that is good without splitting is not necessarily good
with it. The split search evaluates a coarse grid of pullbacks and
activation times in one vectorized pass.

For every combination, each branch is propagated to the height of
each pig. The score counts branches landing on the pig, taking the
minimum over tap errors of $\pm 40$ ms.

Obstacles are ignored at this stage. Surviving proposals pass
through the existing collision-aware evaluation.

## 7. Refusal and Uncertainty

A worker may refuse to shoot when perception is uncertain. Refusing
before the drag starts consumes no bird, so a bounded retry is safe.

After the drag starts, the outcome is unknown. Such a shot is never
retried automatically.
