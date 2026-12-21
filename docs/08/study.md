# Deep Learning, Object Detection and Hybrid Perception

## 1. Artificial Neural Networks

An artificial neuron computes a weighted combination
of its inputs followed by an activation function.

$$
z = \sum_{i=1}^{n} w_i x_i + b
$$

$$
a = f(z)
$$

Where:

- x represents the input features.
- w represents trainable weights.
- b represents the bias.
- f represents the activation function.
- a represents the neuron output.

YEET's original NumPy neural network implements
these operations directly.

## 2. Fully Connected Neural Networks

A fully connected layer transforms an input batch
using matrix multiplication.

$$
Z = XW + b
$$

$$
A = f(Z)
$$

The number of trainable parameters is:

$$
P = n_{\mathrm{in}}n_{\mathrm{out}}
+ n_{\mathrm{out}}
$$

Fully connected networks are useful for structured
feature vectors and numerical prediction tasks.

They become expensive when directly processing
large, flattened images.

## 3. Convolutional Neural Networks

Convolutional neural networks preserve spatial
relationships within an image.

A convolution operation can be expressed as:

$$
Y_{i,j,o}
=
b_o+
\sum_{c=1}^{C_{\mathrm{in}}}
\sum_{u=0}^{K-1}
\sum_{v=0}^{K-1}
X_{i+u,j+v,c}W_{u,v,c,o}
$$

Where:

- X represents input feature maps.
- W represents convolution kernels.
- C_in represents input channels.
- o represents the output channel.
- K represents kernel size.

The same kernel is applied across spatial locations.

This weight sharing allows CNNs to learn reusable
local visual features efficiently.

## 4. Convolution Parameter Complexity

Ignoring biases, standard convolution requires:

$$
P_{\mathrm{standard}}
=
K^2 C_{\mathrm{in}}C_{\mathrm{out}}
$$

Unlike fully connected layers, convolutional
parameter count does not directly depend on
the spatial dimensions of the input image.

## 5. Depthwise Separable Convolution

Depthwise separable convolution decomposes
standard convolution into two operations.

Depthwise convolution processes each input
channel independently.

$$
P_{\mathrm{depthwise}}
=
K^2C_{\mathrm{in}}
$$

Pointwise convolution combines channels
using 1 x 1 kernels.

$$
P_{\mathrm{pointwise}}
=
C_{\mathrm{in}}C_{\mathrm{out}}
$$

Combined parameter count:

$$
P_{\mathrm{separable}}
=
K^2C_{\mathrm{in}}
+
C_{\mathrm{in}}C_{\mathrm{out}}
$$

This decomposition reduces computational cost
and parameter count.

MobileNet architectures make extensive use of
depthwise separable operations.

## 6. Feature Maps and Output Stride

Convolutional layers transform images into
spatial feature maps.

Output stride describes the reduction between
input and output spatial dimensions.

$$
H_{\mathrm{out}}=\frac{H_{\mathrm{in}}}{s}
$$

$$
W_{\mathrm{out}}=\frac{W_{\mathrm{in}}}{s}
$$

For YEET:

$$
\frac{384}{4}=96
$$

Therefore, the detector produces 96 x 96
output heatmaps from 384 x 384 input images.

A smaller output stride provides finer spatial
resolution for small-object detection.

## 7. Multi-Scale Feature Fusion

Different network depths capture different
levels of visual information.

Early layers preserve:

- Edges
- Textures
- Colors
- Fine spatial detail

Deeper layers capture:

- Shape
- Object appearance
- Semantic context

Multi-scale fusion combines these representations.

This is particularly useful when objects occupy
only a small fraction of the observation.

## 8. Transfer Learning

Transfer learning initializes part of a neural
network using previously learned parameters.

Instead of learning every feature from random
initialization, a pretrained backbone provides
existing visual representations.

The optimization objective becomes:

$$
\theta^*
=
\operatorname*{arg\,min}_{\theta}
\mathcal{L}_{\mathrm{target}}(\theta)
$$

Initialization is performed using pretrained
parameters rather than entirely random weights.

YEET uses a pretrained MobileNetV3 Small backbone
and trains a custom detection architecture.

## 9. Anchor-Free Object Detection

Anchor-free detection predicts objects without
requiring predefined anchor-box templates.

A bounding box is represented by:

$$
B=(c_x,c_y,w,h)
$$

Where:

- c_x and c_y represent the object center.
- w and h represent bounding-box dimensions.

YEET predicts object centers using class-specific
heatmaps and reconstructs geometry using
regression outputs.

## 10. Gaussian Center Heatmaps

Each object center is represented by a Gaussian
response around its target grid location.

$$
Y(x,y)
=
\exp\left(
-\frac{(x-c_x)^2+(y-c_y)^2}
{2\sigma^2}
\right)
$$

The response is strongest at the target center
and decreases with spatial distance.

When multiple objects of one class contribute
heatmaps, their responses can be combined
using the element-wise maximum.

$$
Y_c(x,y)
=
\max_{k \in C_c}Y_k(x,y)
$$

This produces a dense spatial target for
center-based object detection.

## 11. Center Offset Regression

Dividing image coordinates by output stride
introduces grid quantization.

The integer target grid location is:

$$
g_x=\left\lfloor\frac{c_x}{s}\right\rfloor
$$

$$
g_y=\left\lfloor\frac{c_y}{s}\right\rfloor
$$

The residual center offsets are:

$$
\delta_x=\frac{c_x}{s}-g_x
$$

$$
\delta_y=\frac{c_y}{s}-g_y
$$

The reconstructed image center is:

$$
\hat{c}_x=s(g_x+\hat{\delta}_x)
$$

$$
\hat{c}_y=s(g_y+\hat{\delta}_y)
$$

Offset regression reduces localization errors
introduced by the discrete output grid.

## 12. Bounding-Box Size Regression

Bounding-box dimensions are represented in
logarithmic grid units.

$$
t_w=\ln\left(\frac{w}{s}\right)
$$

$$
t_h=\ln\left(\frac{h}{s}\right)
$$

Predicted dimensions are reconstructed using:

$$
\hat{w}=s\exp(\hat{t}_w)
$$

$$
\hat{h}=s\exp(\hat{t}_h)
$$

Exponential reconstruction ensures positive
predicted dimensions.

## 13. Sigmoid Activation

The sigmoid function maps real-valued logits
into the interval between zero and one.

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

Class heatmaps use sigmoid activation to
produce class-specific detection scores.

These scores should not automatically be
interpreted as calibrated probabilities.

## 14. Modified Focal Loss

Dense object detection produces many more
background locations than positive centers.

Modified focal loss reduces the influence
of easy background examples.

For prediction p and Gaussian target y:

$$
L(p,y)=
\begin{cases}
-(1-p)^\alpha\ln(p), & y=1\\
-(1-y)^\beta p^\alpha\ln(1-p), & y<1
\end{cases}
$$

The full heatmap objective is normalized
using the number of positive centers.

$$
\mathcal{L}_{\mathrm{heatmap}}
=
\frac{
\sum_{c,x,y}L(p_{cxy},Y_{cxy})
}{
\max(1,N_{\mathrm{positive}})
}
$$

This formulation emphasizes difficult
classification examples.

## 15. Smooth L1 Loss

Smooth L1 combines quadratic behavior near
zero error with linear behavior for larger errors.

For residual r:

$$
\ell_\beta(r)=
\begin{cases}
\frac{r^2}{2\beta},
& |r|<\beta\\
|r|-\frac{\beta}{2},
& |r|\geq\beta
\end{cases}
$$

Localization loss is computed only where
positive-center geometry targets exist.

This prevents background locations from
contributing arbitrary geometry targets.

## 16. Combined Detection Objective

YEET combines heatmap classification and
bounding-box localization into one objective.

$$
\mathcal{L}_{\mathrm{total}}
=
\mathcal{L}_{\mathrm{heatmap}}
+
\lambda\mathcal{L}_{\mathrm{geometry}}
$$

The current implementation uses:

$$
\lambda=2
$$

Both objectives are optimized jointly.

## 17. Automatic Differentiation

Automatic differentiation computes derivatives
through a sequence of tensor operations.

Using the chain rule:

$$
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial y}
\frac{\partial y}{\partial x}
$$

PyTorch records operations needed for gradient
computation and propagates gradients backward
through the computation graph.

YEET's original NumPy framework implements
backpropagation explicitly.

The PyTorch detector delegates differentiation
to the automatic differentiation engine.

## 18. AdamW Optimization

Adam maintains exponential moving averages
of gradients and squared gradients.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

Bias-corrected estimates are:

$$
\hat{m}_t=\frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t=\frac{v_t}{1-\beta_2^t}
$$

AdamW applies decoupled weight decay:

$$
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta
\frac{\hat{m}_t}
{\sqrt{\hat{v}_t}+\epsilon}
$$

Where:

- eta represents learning rate.
- lambda represents weight decay.
- epsilon provides numerical stabilization.

## 19. Gradient Clipping

Gradient clipping limits the magnitude of
parameter gradients.

For a maximum gradient norm G:

$$
g_{\mathrm{clipped}}
=
g\min\left(1,\frac{G}{\|g\|_2}\right)
$$

This reduces the effect of excessively
large optimization updates.

YEET uses a maximum gradient norm of 10.

## 20. Local Maximum Extraction

An object-center candidate should correspond
to a local peak in the predicted heatmap.

A location is considered a local maximum if:

$$
H(x,y)
=
\max_{(u,v)\in\mathcal{N}(x,y)}
H(u,v)
$$

Local peak extraction reduces the number
of neighboring candidate detections.

## 21. Intersection over Union

Intersection over Union measures bounding-box overlap.

$$
\operatorname{IoU}(A,B)
=
\frac{|A\cap B|}{|A\cup B|}
$$

The value ranges from zero to one.

Higher IoU indicates greater spatial agreement
between predicted and reference boxes.

## 22. Non-Maximum Suppression

Non-maximum suppression removes redundant
detections by comparing overlapping proposals.

The highest-scoring remaining detection
is selected first.

Lower-scoring detections of the same class
are suppressed when:

$$
\operatorname{IoU}(A,B)>\tau
$$

YEET applies class-aware suppression during
detection decoding and tiled reconciliation.

## 23. Tiled Inference

Small objects may lose important visual
information when full-resolution images
are resized to a small network input.

Tiled inference divides an image into
overlapping local regions.

Local coordinates are converted into global
image coordinates using tile offsets.

$$
x_{\mathrm{global}}
=
x_{\mathrm{local}}+x_{\mathrm{tile}}
$$

$$
y_{\mathrm{global}}
=
y_{\mathrm{local}}+y_{\mathrm{tile}}
$$

Overlapping tiles reduce boundary-related
detection failures.

Ownership regions and global suppression
prevent duplicate counting.

## 24. Precision and Recall

Precision measures the proportion of accepted
predictions that are correct.

$$
\mathrm{Precision}=
\frac{TP}{TP+FP}
$$

Recall measures the proportion of reference
objects successfully detected.

$$
\mathrm{Recall}=
\frac{TP}{TP+FN}
$$

False positives reduce precision.

False negatives reduce recall.

## 25. F1 Score

F1 is the harmonic mean of precision and recall.

$$
F_1=
2\frac{PR}{P+R}
$$

An equivalent formulation is:

$$
F_1=
\frac{2TP}{2TP+FP+FN}
$$

F1 balances missed detections against
incorrect detections.

## 26. Average Precision

Average Precision summarizes the
precision-recall relationship.

Conceptually:

$$
AP=\int_0^1p_{\mathrm{interp}}(r)\,dr
$$

A 101-point interpolation approximates
this integral using:

$$
AP=
\frac{1}{101}
\sum_{k=0}^{100}
p_{\mathrm{interp}}\left(\frac{k}{100}\right)
$$

AP50 evaluates detection matching using
an IoU threshold of 0.50.

AP75 uses an IoU threshold of 0.75.

## 27. Mean Average Precision

Mean Average Precision averages AP
across detection classes.

$$
mAP_t=
\frac{1}{C}
\sum_{c=1}^{C}AP_{c,t}
$$

The multi-threshold mAP metric averages
over ten IoU thresholds.

$$
mAP_{50:95}
=
\frac{1}{10}
\sum_{k=0}^{9}
mAP_{0.50+0.05k}
$$

This metric evaluates both classification
and localization quality.

## 28. Domain Shift

Domain shift occurs when the distribution
of deployment data differs from training data.

$$
P_{\mathrm{train}}(X,Y)
\neq
P_{\mathrm{deployment}}(X,Y)
$$

Synthetic images may differ from real
gameplay in:

- Background complexity
- Occlusion
- Object scale
- Rendering conditions
- Structural context
- Distracting visual features

High synthetic accuracy does not guarantee
high real-domain accuracy.

## 29. Domain Adaptation

Domain adaptation fine-tunes an existing
model using target-domain observations.

YEET combines real and synthetic samples.

A general mixed-domain objective is:

$$
\mathcal{L}_{\mathrm{mixed}}
=
(1-\rho)\mathcal{L}_{\mathrm{synthetic}}
+
\rho\mathcal{L}_{\mathrm{real}}
$$

The current sampling ratio is:

$$
\rho=
\frac{768}{2816}
\approx0.2727
$$

This expresses the intended real-sample
proportion rather than an exact independent
weight applied to each domain's loss.

## 30. Hard Negative Mining

Hard negatives are background observations
that a detector incorrectly identifies
as target objects.

Instead of repeatedly training on easy
background regions, hard-example mining
prioritizes problematic observations.

YEET uses previous neural proposals that
do not overlap reference entities to guide
real-image crop sampling.

Object annotations inside these crops
remain part of the training targets.

## 31. Catastrophic Forgetting

Fine-tuning on a narrow dataset can reduce
performance on previously learned tasks.

Synthetic replay mitigates this effect by
retaining examples from the original domain
during adaptation.

Synthetic AP50 remained nearly unchanged
after real-domain fine-tuning.

Some degradation occurred at stricter
synthetic localization thresholds.

## 32. Hybrid Perception

A hybrid perception system combines
multiple sources of visual evidence.

A conceptual representation is:

$$
H=C\cup V(N\setminus C)
$$

Where:

- C represents classical detections.
- N represents neural detections.
- V represents contextual verification.
- H represents reconciled hybrid detections.

The set expression represents spatially
matched entities conceptually, rather than
literal set comparison of bounding boxes.

The classical system preserves reliable
recognition and contextual information.

The learned system proposes additional objects.

Contextual verification suppresses
incorrect and duplicate neural proposals.

## 33. Complementary Models

Different perception systems may exhibit
different precision-recall characteristics.

In the reserved development layout:

- Classical perception achieved perfect precision
  but missed ten reference entities.
- Learned perception recovered all reference
  entities but introduced false positives.
- Hybrid verification preserved the recoveries
  while rejecting incorrect proposals.

This illustrates the practical advantage
of combining complementary recognition methods.

## 34. Evaluation Independence

Training, validation and test datasets
serve different purposes.

Training data updates model parameters.

Validation data guides configuration and
model-development decisions.

Independent test data measures generalization
after model development is complete.

Repeated observations of the same scene
should not be treated as independent evidence
of broad gameplay generalization.

YEET's current real-domain results are
development measurements.

Independent evaluation across unseen levels
remains necessary.

## 35. Future Use of the From-Scratch Network

YEET's original NumPy neural network is
not currently used by CenterDetector.

It remains suitable for future structured
prediction tasks such as:

- Expected shot effectiveness.
- Predicted structural damage.
- Score-gain estimation.
- Candidate trajectory ranking.
- Victory probability.
- Experience-driven strategy evaluation.

This separates convolutional visual perception
from learned numerical decision-making.