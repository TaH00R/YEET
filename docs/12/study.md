# Aim Correction, Breach Cost and Retry Memory

## 1. Aim Correction

For a planned launch from $(x_0,y_0)$ with velocity $\mathbf{v}$ and a
candidate turn $\theta$, let $\mathbf{v}'=R(\theta)\mathbf{v}$. A trail
dot $(x_i,y_i)$ is compared with the path at the same $x$:

$$
t_i=\frac{x_i-x_0}{v'_x},\qquad
e_i=\frac{y_i-\left(y_0+v'_yt_i-\tfrac12gt_i^2\right)}
{\sqrt{1+m_i^2}}
$$

where $m_i$ is the path's slope. The cost of a shot is the median of
$|e_i|$, so stray dots have little influence.

With $n$ measured shots, the turn minimizes:

$$
\operatorname{median}_{k}E_k(\theta)+\frac{\theta^2}{n}
$$

over the last six shots. The second term keeps the turn small until
there is evidence for it. Dots after an ability tap are ignored.

Angle alone predicted later shots as well as angle and speed
together, so speed is not corrected.

## 2. Breach Cost

The cost of a path is the material strength it crosses before a pig,
scaled by impact speed. With cost $c$, half cost $h$ and maximum
bonus $B$:

$$
b(c)=\frac{B}{1+c/h}
$$

Hills have infinite cost. The bonus applies only when no pig kill is
predicted, and stays below the reward for one.

## 3. Retry Memory

An attempt is a sequence of launches with pig counts between them. A
retry replays the longest productive opening and excludes the shots
already tried after it. The recorded launch is only used when the pig
count matches.

Replays make outcomes easier to repeat, but add little new data.
