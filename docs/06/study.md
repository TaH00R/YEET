
# Computer Vision, Active Perception and Autonomous Control

## 1. Template matching

Template matching measures how closely a visual reference
resembles a region within an observation.

Normalized correlation and normalized appearance distance
are common approaches.

A general normalized cross-correlation formulation is:

$$
R(x,y)=
\frac{
\sum_{u,v}(T(u,v)-\bar{T})(I(x+u,y+v)-\bar{I})
}{
\sqrt{
\sum_{u,v}(T(u,v)-\bar{T})^2
\sum_{u,v}(I(x+u,y+v)-\bar{I})^2
}
}
$$

Where:

- T is the template.
- I is the observation.
- R is the response at a candidate position.
- The overbars denote mean intensity.

This illustrates the general template-matching principle.
Individual YEET classifiers may use different similarity
metrics and masking strategies.

## 2. Appearance classification

An entity can be classified by selecting the species with
the strongest appearance match.

$$
\hat{c}=\operatorname*{arg\,max}_{c\in C} S(I,c)
$$

Where:

- C is the set of supported classes.
- I is an observed image region.
- S is the appearance similarity.
- The predicted class is the highest-scoring class.

The classification margin is:

$$
m=S_1-S_2
$$

Where S1 and S2 are the two highest class scores.

A large similarity with a small margin can indicate ambiguity.

A basic acceptance rule is:

$$
S_1\geq\tau_s
\quad\land\quad
m\geq\tau_m
$$

Appearance scores are not automatically calibrated
probabilities of correctness.

## 3. Classification cascades

Exhaustive template matching becomes expensive as the
recognition database grows.

A cascade first uses inexpensive descriptors to shortlist
promising classes and templates.

$$
C_k=\operatorname{TopK}_{c\in C} q(I,c)
$$

Detailed appearance matching is then restricted to the
shortlisted candidates.

$$
\hat{c}=\operatorname*{arg\,max}_{c\in C_k} S(I,c)
$$

The trade-off is reduced computation versus the possibility
of excluding the correct class or its best template.

This was demonstrated by the optimized appearance-classifier
experiments.

## 4. Contextual recognition

Appearance alone is insufficient when background regions
resemble game entities.

Contextual evidence includes:

- Distance from the slingshot
- Candidate size
- Ground and terrain overlap
- Queue geometry
- Support from independent detectors
- Appearance confidence

Acceptance can be represented as:

$$
A(e)=
A_{\mathrm{appearance}}(e)
\land
A_{\mathrm{geometry}}(e)
\land
A_{\mathrm{context}}(e)
$$

This reduces grass false positives without requiring a
single globally aggressive appearance threshold.

## 5. Active perception

Passive perception observes the environment without
deliberately changing the observation.

Active perception selects actions that can improve the
quality of available evidence.

A conceptual action-selection objective is:

$$
a^*=
\operatorname*{arg\,max}_{a\in A}
\left[
\mathbb{E}\left(H(X\mid O)-H(X\mid O,O_a)\right)
-\lambda C(a)
\right]
$$

Where:

- X represents unknown environment state.
- O represents existing observations.
- Oa represents a possible new observation.
- H represents uncertainty.
- C represents inspection cost.
- Lambda controls the cost-information trade-off.

YEET currently uses rule-based inspection policies rather
than explicitly optimizing this information-theoretic
objective.

Native zoom and camera panning provide additional visual
evidence for uncertain or occluded entities.

## 6. Camera registration

Camera movement changes the screen coordinates of entities.

For uniform scaling and translation:

$$
\mathbf{p}'=s\mathbf{p}+\mathbf{t}
$$

In homogeneous coordinates:

$$
\begin{bmatrix}
x'\\
y'\\
1
\end{bmatrix}
=
\begin{bmatrix}
s&0&t_x\\
0&s&t_y\\
0&0&1
\end{bmatrix}
\begin{bmatrix}
x\\
y\\
1
\end{bmatrix}
$$

The inverse transformation is:

$$
\mathbf{p}=\frac{\mathbf{p}'-\mathbf{t}}{s}
$$

This maps a detection from a zoomed observation back into
overview coordinates.

## 7. Robust transformation estimation

Feature matching identifies corresponding visual points.

Candidate correspondences can be represented as:

$$
\mathcal{M}=\{(\mathbf{p}_i,\mathbf{q}_i)\}_{i=1}^{n}
$$

The registration residual is:

$$
r_i=
\left\|
\mathbf{q}_i-
(s\mathbf{p}_i+\mathbf{t})
\right\|_2
$$

A correspondence is considered an inlier when:

$$
r_i\leq\epsilon
$$

The inlier ratio is:

$$
\rho=\frac{N_{\mathrm{inliers}}}{N_{\mathrm{matches}}}
$$

Robust estimation must account for incorrect matches,
stationary interface elements and parallax backgrounds.

High inlier counts alone do not guarantee that a transform
represents the moving gameplay foreground.

## 8. Intersection over Union

Intersection over Union measures bounding-box overlap.

$$
\operatorname{IoU}(A,B)=
\frac{|A\cap B|}{|A\cup B|}
$$

IoU is used for:

- Duplicate suppression
- Entity association
- Multiview reconciliation
- Regression evaluation

An IoU of 1 denotes identical boxes.
An IoU of 0 denotes non-overlapping boxes.

The recorded multiview pig projections achieved 0.8403 IoU.

## 9. Spatial inventory consensus

Raw detection counts fluctuate because of animation,
occlusion and classification errors.

For a set of observations, YEET associates detections into
persistent spatial tracks.

Track support can be expressed as:

$$
q_i=\frac{1}{N}\sum_{t=1}^{N}d_{i,t}
$$

Where:

- N is the number of observations.
- d(i,t) equals 1 when track i is observed in frame t.
- q(i) represents the track's observation support.

The inventory is derived from supported tracks rather than
blindly trusting a single frame.

## 10. Elliptical association gates

Waiting birds can move differently along horizontal and
vertical axes.

A circular gate treats both directions equally.

An elliptical gate permits different horizontal and
vertical tolerances:

$$
D^2=
\left(\frac{\Delta x}{r_x}\right)^2+
\left(\frac{\Delta y}{r_y}\right)^2
$$

A candidate association may be accepted when:

$$
D^2\leq1
$$

Increasing the vertical tolerance helps associate a bird
across jumping or idle animations while maintaining tighter
horizontal constraints between adjacent birds.

## 11. Event-driven inventory

Available birds are determined by confirmed consumption
events rather than detection counts:

$$
B_{\mathrm{available}}(t)
=
B_0-\sum_{i=1}^{t}L_i
$$

Where Li represents a uniquely confirmed launch event.

Repeated event delivery must not consume additional birds.

For an event identifier e:

$$
f(f(S,e),e)=f(S,e)
$$

This property is called idempotency.

Inventory exhaustion and completion are different states.

The final bird may have been consumed while its shot is
still in progress.

## 12. Optical character recognition

Score recognition consists of:

1. Result-screen localization.
2. Foreground extraction.
3. Individual glyph segmentation.
4. Digit classification.
5. Confidence and ambiguity checks.
6. Numeric reconstruction.

For recognized digits d1 through dn:

$$
V=\sum_{i=1}^{n}d_i10^{n-i}
$$

Touching digits can create a single connected component.

Segmentation recovery evaluates alternative cuts and
rejects splits without sufficient recognition evidence.

Calibration examples must be distinguished from independent
evaluation samples.

## 13. Autonomous mastery

A victory is not necessarily a mastered level.

YEET's current progression policy is:

$$
M=
\mathbb{1}[
\mathrm{victory}
\land
\mathrm{stars}=3
]
$$

An ordinary victory with insufficient stars triggers
another attempt.

Attempt history provides evidence for adjusting opening-shot
selection and avoiding previously ineffective strategies.

This is experience-guided planning, not yet proof that the
agent has learned an optimal policy.

## 14. Occlusion-aware recognition

An occluded object's detected bounding box may represent
only part of its actual visible extent.

This can cause template searches to use incorrect scales.

The loaded-bird recovery region uses the slingshot extent:

$$
L=\max(w_s,h_s)
$$

The nominal recovery window size is:

$$
d=\operatorname{round}(0.26L)
$$

At a slingshot extent of 90 pixels:

$$
d=\operatorname{round}(0.26\times90)=23
$$

The implementation also permits a larger window when a
supported candidate has a greater extent.

Recovery requires independent candidate support and
agreement between the original candidate and appearance
classification.

Fragment containment is:

$$
Q=
\frac{|B_{\mathrm{candidate}}\cap B_{\mathrm{recovered}}|}
{|B_{\mathrm{candidate}}|}
$$

The current recovery threshold requires Q to be at least 0.65.

The localized score and margin thresholds are empirical
engineering choices, not universally proven constants.

## 15. Computational caching

Repeated recognition is wasteful when both the observation
region and recognition parameters remain unchanged.

A valid cache key must represent the inputs that determine
the recognition result.

Cache hit rate is:

$$
h=\frac{N_{\mathrm{hits}}}
{N_{\mathrm{hits}}+N_{\mathrm{misses}}}
$$

The benchmark speedup is:

$$
S=\frac{T_{\mathrm{cold}}}{T_{\mathrm{warm}}}
$$

For the recorded loaded-bird experiment:

$$
S=\frac{65.927}{1.219}\approx54.08
$$

This measures the difference between cold and cached
verification, not a 54x improvement in total campaign speed.

## 16. Recommended further study

- Masked template matching
- Occlusion-invariant visual descriptors
- RANSAC and robust estimation
- Bipartite feature association
- Hungarian assignment
- Multiple-object tracking
- Active perception and information gain
- OCR segmentation and confidence calibration
- Event sourcing and idempotency
- Closed-loop autonomous control
- Reproducible computer vision benchmarking
