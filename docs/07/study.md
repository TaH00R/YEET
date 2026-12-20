
# Hybrid Computer Vision and Object Detection

## 1. Classical and learned perception

Classical computer vision uses explicit algorithms
and manually defined visual evidence.

Examples include:

- Color segmentation.
- Connected components.
- Contour extraction.
- Template matching.
- Geometric verification.

Learned computer vision estimates visual decision
functions from training examples.

A learned detector can represent more complex
relationships between appearance, shape, context
and occlusion.

Hybrid perception combines both approaches.

Classical algorithms provide interpretable geometric
and temporal constraints.

Learned algorithms provide greater flexibility
when appearance varies across observations.

## 2. Object detection

Object detection identifies both the category and
spatial location of entities.

An observation can be represented as:

$$
d_i=(c_i,b_i,s_i)
$$

Where:

- $c_i$ is the predicted entity class.
- $b_i$ is its bounding box.
- $s_i$ is its confidence score.

The complete detection output is:

$$
D=\{d_1,d_2,\ldots,d_n\}
$$

Unlike image classification, object detection must
identify multiple entities and their individual
locations.

## 3. Image augmentation

Data augmentation generates transformed training
observations from existing examples.

A transformed entity can be expressed as:

$$
I'=T(I)
$$

Where $T$ is an image transformation.

Common transformations include:

- Scaling.
- Rotation.
- Translation.
- Brightness adjustment.
- Contrast adjustment.
- Occlusion.

A valid augmentation must preserve or correctly
transform the associated training annotations.

## 4. Scaling and rotation

An affine transformation combines geometric
operations using a matrix representation.

For scaling by $s$ and rotation by $\theta$:

$$
\begin{bmatrix}
x'\\
y'
\end{bmatrix}
=
\begin{bmatrix}
s\cos\theta & -s\sin\theta\\
s\sin\theta & s\cos\theta
\end{bmatrix}
\begin{bmatrix}
x\\
y
\end{bmatrix}
+
\begin{bmatrix}
t_x\\
t_y
\end{bmatrix}
$$

Where:

- $s$ is the scale factor.
- $\theta$ is the rotation angle.
- $t_x$ and $t_y$ are translation parameters.

The synthetic generator uses random scaling
and rotation to increase appearance diversity.

## 5. Alpha compositing

Alpha compositing combines foreground and
background pixels.

For a foreground color $F$, background color $B$
and opacity $\alpha$:

$$
C=\alpha F+(1-\alpha)B
$$

Where:

$$
0\leq\alpha\leq1
$$

Transparent sprite regions do not completely
replace the underlying background.

This allows sprite appearances to be placed
over different training backgrounds.

## 6. Pixel ownership

Pixel ownership associates visible pixels with
the entity that currently occupies them.

Define an ownership map:

$$
O(x,y)\in\{-1,0,1,\ldots,n-1\}
$$

An ownership value of -1 indicates background.

Nonnegative ownership values identify individual
entities.

When a new foreground entity covers an existing
entity, ownership of the intersecting pixels
changes.

The resulting ownership map can be used to
reconstruct visible entity geometry.

In the implemented generator, ownership is
determined by thresholding sprite opacity.

## 7. Visibility estimation

An entity's visible fraction is calculated as:

$$
v_i=
\frac{|M_i^{\mathrm{visible}}|}
{|M_i^{\mathrm{original}}|}
$$

Where:

- $M_i^{\mathrm{visible}}$ is its visible pixel mask.
- $M_i^{\mathrm{original}}$ is its original pixel mask.

The implemented placement policy requires:

$$
v_i\geq0.45
$$

An overlapping placement is rejected when it
would reduce an existing entity below this
minimum visibility.

The visibility estimate is based on binary
ownership masks rather than continuous opacity.

## 8. Bounding-box reconstruction

A visible entity bounding box is reconstructed
from the extrema of its owned pixels.

$$
x_{\min}=\min_{(x,y)\in M_i}x
$$

$$
y_{\min}=\min_{(x,y)\in M_i}y
$$

$$
x_{\max}=\max_{(x,y)\in M_i}x+1
$$

$$
y_{\max}=\max_{(x,y)\in M_i}y+1
$$

The resulting dimensions are:

$$
w=x_{\max}-x_{\min}
$$

$$
h=y_{\max}-y_{\min}
$$

The generator produces visible bounding boxes
rather than the complete hidden extent of
partially occluded entities.

## 9. Class-balanced sampling

Uniform sampling over individual sprite assets
can produce class imbalance.

If class $c$ contains $n_c$ sprites:

$$
P(c)=\frac{n_c}{\sum_j n_j}
$$

This would heavily favor pigs because the
sprite registry contains more pig assets.

Instead, a species is sampled before selecting
an individual appearance.

For $K$ species:

$$
P(c)=\frac{1}{K}
$$

Given a selected species:

$$
P(s\mid c)=\frac{1}{n_c}
$$

This produces approximately balanced entity
class frequencies.

## 10. Content-based deduplication

Images can be assigned stable identities using
cryptographic hashing.

YEET uses SHA-256 over image dimensions and
decoded RGB pixel content.

$$
h(I)=\operatorname{SHA256}
(\operatorname{dimensions}(I)\Vert
\operatorname{pixels}(I))
$$

Identical decoded image content produces the
same identity.

This enables exact duplicate detection even
when source filenames differ.

However, exact hashing does not detect all
visually similar or near-duplicate images.

## 11. Dataset partitioning

Training, validation and test sets serve
different purposes.

- Training data optimizes model parameters.
- Validation data guides model selection.
- Test data estimates final generalization.

Randomly splitting individual gameplay frames
can introduce data leakage.

Consecutive frames and repeated attempts may
contain nearly identical scene content.

A level-aware split instead requires:

$$
L_{\mathrm{train}}\cap
L_{\mathrm{validation}}=\varnothing
$$

$$
L_{\mathrm{train}}\cap
L_{\mathrm{test}}=\varnothing
$$

$$
L_{\mathrm{validation}}\cap
L_{\mathrm{test}}=\varnothing
$$

Where each set contains physical level identities.

This requires accurate level provenance.

Unidentified recordings must not automatically
be assigned to held-out evaluation.

## 12. Intersection over union

Intersection over union measures the spatial
agreement between two bounding boxes.

$$
\operatorname{IoU}(A,B)=
\frac{|A\cap B|}{|A\cup B|}
$$

An equivalent formulation is:

$$
\operatorname{IoU}(A,B)=
\frac{|A\cap B|}
{|A|+|B|-|A\cap B|}
$$

IoU ranges from zero to one.

Higher IoU indicates stronger spatial agreement.

YEET's pseudo-label selection requires an IoU
of at least 0.60 for sprite-based entities.

Slingshot agreement requires an IoU of at
least 0.80.

## 13. Pseudo-labelling

Pseudo-labelling uses an existing model or
algorithm to generate provisional annotations
for unlabelled observations.

In the current system, the classical perception
engine acts as the teacher.

For an observation $I$:

$$
D_1=T_{\mathrm{teacher}}(I)
$$

A second observation is generated using a
photometric transformation:

$$
D_2=T_{\mathrm{teacher}}(A(I))
$$

A prediction is retained when its class, context,
location and confidence agree sufficiently
between the observations.

Agreement does not guarantee correctness.

Both observations use the same teacher and
can therefore share systematic errors.

## 14. Classification margins

A classification margin measures the separation
between competing appearance predictions.

$$
m=s_1-s_2
$$

Where:

- $s_1$ is the highest appearance score.
- $s_2$ is the second-highest appearance score.

A pseudo-label is accepted only when the score
and margin exceed the selected thresholds.

$$
s_1\geq\tau_s
\quad\land\quad
m\geq\tau_m
$$

Appearance scores and margins are selection
criteria, not calibrated probabilities of
prediction correctness.

## 15. Hard-example mining

Hard examples are observations that challenge
an existing recognition system.

Examples include:

- Partial occlusion.
- Low-confidence entities.
- Background false positives.
- Species confusion.
- Poor localization.
- Scale disagreement.

The mining process preserves both uncertain
and rejected candidates for future analysis.

Rejected observations must not automatically
be interpreted as negative examples.

A rejected candidate may contain a genuine
entity missed by the teacher.

Incorrect negative labelling can reinforce
existing recognition failures.

## 16. Normalized bounding boxes

Detection labels can represent bounding boxes
using normalized center coordinates.

For image dimensions $W$ and $H$:

$$
c_x=\frac{x+w/2}{W}
$$

$$
c_y=\frac{y+h/2}{H}
$$

$$
w_n=\frac{w}{W}
$$

$$
h_n=\frac{h}{H}
$$

The exported representation is:

$$
(c,c_x,c_y,w_n,h_n)
$$

Where $c$ is the integer class identifier.

Normalization allows coordinates to be expressed
independently of the absolute image dimensions.

## 17. Domain adaptation

Synthetic and real observations may have
different visual distributions.

This difference is known as a domain gap.

A model trained exclusively on synthetic data
may struggle with actual gameplay observations.

Domain adaptation attempts to reduce this
distribution mismatch using real observations.

Potential approaches include:

- Fine-tuning.
- Pseudo-labelling.
- Realistic augmentation.
- Hard-example mining.
- Transfer learning.

The current dataset infrastructure provides
the foundation for these methods.

Actual learned domain adaptation remains
future work.

## 18. Multi-source perception fusion

A hybrid system can combine predictions from
different recognition mechanisms.

Conceptually:

$$
D_{\mathrm{hybrid}}=
F(D_{\mathrm{classical}},D_{\mathrm{learned}})
$$

Where $F$ represents a perception fusion policy.

Possible fusion evidence includes:

- Bounding-box agreement.
- Species agreement.
- Detection confidence.
- Scene context.
- Temporal consistency.
- Entity existence probability.

A complete fusion system should preserve
uncertainty rather than requiring every
observation to produce a definitive decision.

This is the intended architecture for the
upcoming learned perception backend.
