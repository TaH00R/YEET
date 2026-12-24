# Study Notes

**Topic:** Metadata Intelligence, Hybrid Detection and Runtime ML Integration

## 1. Static Analysis

Static analysis examines a program or data representation
without executing its original instructions.

YEET uses static analysis to inspect supported metadata
instructions and recover analytical information.

Advantages include:

- Deterministic inspection.
- Reduced runtime dependency.
- Explicit handling of unsupported instructions.
- Reproducible inventory analysis.

## 2. Binary File Formats

Binary metadata formats can contain multiple representation
layers, including compression and serialized bytecode.

A format inspection process examines:

- File signatures.
- Entropy.
- Header fields.
- Serialization conventions.
- Instruction and constant representations.

Successful decoding does not automatically establish
correct interpretation of the decoded fields.

## 3. Semantic Entity Classification

Internal definition names do not always correspond directly
to human-readable object categories.

An alias mapping converts internal identifiers into
normalized semantic classes.

Unknown definitions must remain explicitly unresolved.

Incorrect classification at this stage can contaminate
downstream inventory expectations.

## 4. Coordinate Transformation

Metadata and screenshots can represent positions in
different coordinate systems.

A uniform-scale transformation is defined as:

$$
p_s = sRp_w+t
$$

Where:

- p_s is the screenshot position.
- p_w is the metadata position.
- s is the scale.
- R represents axis orientation.
- t is the translation.

YEET evaluates vertical axis orientation and fits scale
and translation using corresponding observed entities.

## 5. Root Mean Square Error

RMSE measures the magnitude of positional discrepancies.

$$
RMSE =
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}
\|\hat p_i-p_i\|^2
}
$$

A smaller RMSE indicates better agreement.

However, evaluating fitted points does not establish
generalization to unseen points.

## 6. Minimum-Cost Assignment

When object identities are unknown, predicted positions
must be associated with observed positions.

A cost matrix is constructed:

$$
C_{ij} = \|\hat p_i-p_j\|
$$

The assignment objective minimizes the total cost:

$$
\min_X \sum_i \sum_j C_{ij}X_{ij}
$$

Hungarian assignment supports globally optimized
one-to-one matching.

Matching by species prevents incompatible assignments.

## 7. Runtime State Versus Initial State

Serialized positions represent an initial configuration.

Runtime positions change due to:

- Entity movement.
- Loading and launching.
- Camera movement.
- Structural collapse.
- Collision and destruction.

Initial metadata therefore acts as contextual evidence
rather than authoritative live observation.

## 8. Inventory Distance

Inventory similarity can be measured through count
differences.

$$
D =
\sum_c |n_c-\hat n_c|
+
|p-\hat p|
$$

Where:

- n_c represents observed birds of class c.
- hat n_c represents expected birds.
- p represents observed pigs.
- hat p represents expected pigs.

Multiple levels can produce identical inventory vectors.

Inventory distance is useful for candidate ranking,
but it cannot independently establish level identity.

## 9. Domain Adaptation V2

Real-domain adaptation reduces differences between
synthetic training data and actual observations.

The current sample proportions are:

$$
\rho =
\frac{512}{1024+512}
=
\frac{1}{3}
$$

Approximately one-third of the sampled training data
consists of real gameplay crops.

This represents a sampling ratio, not an explicit
domain-specific loss weighting.

Synthetic replay helps retain previously learned features.

## 10. Learning Rate Reduction

Fine-tuning generally uses smaller learning rates than
initial training.

The V2 learning rate is:

$$
\eta = 3 \times 10^{-5}
$$

A smaller learning rate reduces parameter displacement
during adaptation.

It may mitigate catastrophic forgetting, but knowledge
retention must still be measured independently.

## 11. Oversampling

Oversampling increases the probability of selecting
particular training observations.

YEET reuses additional real frames more frequently to
increase exposure to their represented classes.

Benefits include:

- Increased exposure to underrepresented classes.
- Better utilization of limited annotated data.

Risks include:

- Memorization.
- Reduced effective sample diversity.
- Overfitting to particular scene layouts.

## 12. Complementary Perception Systems

Different detection pipelines can excel at different
recognition tasks.

A single verification policy may suppress useful
detections from another model.

YEET observed:

- Higher learned bird recall.
- Higher hybrid pig precision and recall.

These complementary characteristics motivate
category-specific routing.

## 13. Species-Routed Detection

Let N represent neural predictions and H represent
hybrid predictions.

The routed observation set is:

$$
R =
\{x \in N : c(x) \in B\}
\cup
\{x \in H : c(x)=pig\}
$$

Where B is the set of supported bird classes.

This avoids applying the same verifier to every class.

Routing is a development-selected policy and must
be independently evaluated.

## 14. Precision-Recall Trade-Off

A stricter verification policy may increase precision
while reducing recall.

Permissive acceptance can recover more true entities
but may introduce false positives.

The optimal policy depends on downstream requirements.

For gameplay planning, a missed target and an invented
target can produce different forms of failure.

## 15. Metadata Constraints

Expected inventory can constrain observed candidates.

Missing observations are defined conceptually as:

$$
M(c)=\max(0,E(c)-O(c))
$$

Surplus observations are:

$$
S(c)=\max(0,O(c)-E(c))
$$

Where E is expected count and O is observed count.

Counts do not establish the location of missing objects.

YEET therefore reports uncertainty without creating
fabricated detections.

## 16. Ambiguity Preservation

The highest-ranked candidate is not necessarily correct.

When several explanations have similar evidence, an
agent should preserve uncertainty rather than commit
prematurely to one hypothesis.

Independent identity verification is required before
activating restrictive metadata filtering.

## 17. World-State Representation

A world state combines structured observations such as:

- Entity geometry.
- Semantic categories.
- Slingshot coordinates.
- Ability profiles.
- Frame timestamps.
- Observation completeness.

Separating perception from world representation allows
planning algorithms to avoid direct image processing.

## 18. Persistent Entity Tracking

Individual observations may disappear temporarily
due to occlusion or detection errors.

Persistent tracking associates observations across time
to maintain entity identity and estimated existence.

A missing observation does not necessarily imply
entity destruction.

## 19. Observation Completeness

A detector may produce valid observations without
observing every entity.

Partial coverage must remain distinguishable from
complete coverage.

YEET preserves partial coverage when bird inventory
cannot be established reliably.

## 20. Persistent Inference Processes

Repeatedly initializing a model introduces overhead from:

- Python startup.
- Framework imports.
- Checkpoint loading.
- GPU initialization.
- Memory allocation.

A persistent worker amortizes initialization across
multiple inference requests.

## 21. Interprocess Communication

Interprocess communication allows independently running
components to exchange information.

YEET uses a request-response protocol between the
core process and the neural inference worker.

This keeps the PyTorch environment separate from the
classical perception environment.

The current transport adds measurable overhead.

## 22. Cold and Warm Inference

Cold inference includes initialization and first-use
execution overhead.

Warm inference measures requests after initialization.

These measurements should be reported separately when
evaluating runtime performance.

The current live benchmark includes the first request.

## 23. Shadow Execution

Shadow execution runs a proposed decision pipeline
without allowing it to control the production system.

Benefits include:

- Safe comparison against established behaviour.
- Runtime performance observation.
- Failure diagnosis.
- Regression detection.

YEET's learned perception and metadata reconciliation
remain in shadow mode.

## 24. Evaluation Leakage

A test dataset ceases to provide fully independent
evidence when its results influence system design.

Although the six latest gameplay scenes were excluded
from model adaptation, they influenced species routing.

A separate evaluation dataset is required to confirm
routing generalization.

## 25. Ability-Aware Planning Preview

Ordinary projectile planning evaluates launch parameters.

Ability-aware planning expands the action space:

$$
a =
(d,\theta,t_a,q)
$$

Where:

- d is pullback distance.
- theta is launch angle.
- t_a is ability activation time.
- q is an optional activation target.

Different abilities may modify velocity, produce
multiple trajectories or change predicted interactions.

Day 13 will introduce provisional analytical ability
models for evaluating these additional decisions.