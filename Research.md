# YEET — Research & Development Specification

**Research direction:** Adaptive Neuro-Symbolic Physical Planning  
**Revision:** 1.0 — 26 December 2026  
**Status:** Proposed architecture; experimental results pending  
**Primary objective:** Autonomous three-star completion of supported Angry Birds PC levels, including levels not encountered during development.  
**Secondary objective:** Competitive performance on previously unseen AIBIRDS levels through an authorized competition interface.

---

## 1. Executive decision

YEET should evolve from a trajectory-driven automation agent into an adaptive physical reasoning system. Rather than attempting every possible AI architecture or relying solely on a simulated replica, build on the strongest ideas demonstrated by historical competition agents:

- **BamBirds:** qualitative reasoning, symbolic planning, online adaptation and persistent search.
- **Agent X:** controlled exploration of credible alternatives instead of deterministic greedy selection.
- **DataLab Birds:** structure-sensitive strategy generation.
- **Eagle's Wing:** learned shot evaluation using engineered scene and action features.
- **Beau Rivage:** selection among alternative strategies.
- **SimbaDD:** simulation-based evaluation as a complementary technique (2019 runner-up, not champion).

The proposed original contribution is **uncertainty-aware multi-fidelity physical planning with adaptive strategy selection**. Build an independent reasoning engine and generic physical model, not a recreation of the commercial game, its artwork, levels, or assets. Keep the existing game controller as an external adapter. Study publicly released agent implementations subject to their licenses; do not wholesale combine their source code.

### Core hypothesis

A system that proposes actions through qualitative reasoning, ranks them with learned utility, validates uncertain interactions with selective physics simulation, and explores alternatives using adaptive search will achieve better held-out level performance than the current YEET baseline or any single component in isolation.

This hypothesis must be tested. A simulator cannot guarantee three stars in a partially observed, imperfectly modeled environment.

---

## 2. Evidence from prior competitions

| Year | Main/standard-track champion | Research takeaway |
|---|---|---|
| 2012 | Naive Agent | A simple baseline must be beaten |
| 2013 | Beau Rivage | Structural strategies and multi-armed bandit selection |
| 2014–2015 | DataLab Birds | Qualitative structural analysis and specialized heuristics |
| 2016 | BamBirds | Symbolic reasoning and strategic planning |
| 2017–2018 | Eagle's Wing | Multi-strategy structural analysis and ML-assisted utility |
| 2019 | BamBirds | Lookahead, qualitative reasoning and search |
| 2021 | Agent X | Exploration of credible alternatives |
| 2022 | BamBirds | Improved hybrid architecture |

The official archive did not contain a verified main result for 2020 or confirmed 2023 results at the time of this research. Novelty-track winners are not conflated with standard-track winners.

### 2.1 Selected head-to-head results

| Event | Agent | Score |
|---|---|---:|
| 2019 grand final | BamBirds | 228,050 |
| 2019 grand final | SimbaDD | 195,350 |
| 2021 semifinal | BamBirds 2021 | 312,910 |
| 2021 semifinal | Agent X | 270,200 |
| 2021 grand final | Agent X | 257,330 |
| 2021 grand final | BamBirds 2021 | 168,290 |
| 2022 grand final | BamBirds | 172,320 |
| 2022 grand final | Agent X | 169,890 |

Agent X solved all eight 2021 grand-final levels. The semifinal reversal illustrates why no single tournament determines universal superiority. In 2019, deep-RL entrant MMC ranked seventh; this is evidence about that implementation, not a proof that modern RL cannot succeed.

The 2023 BamBirds analysis describes the limitations of accurate long-horizon simulation from noisy observations and supports more flexible interactions between planning modules. Simulation should be used for bounded physical questions and comparative evidence rather than trusted as exact future ground truth.

Official results: [2019](https://aibirds.org/past-competitions/2019-competition/results/), [2021](https://aibirds.org/past-competitions/2021-competition/results/), [2022](https://www.aibirds.org/past-competitions/2022-competition/results/).

---

## 3. Architectural principles

1. Preserve working YEET components and establish an immutable baseline before redesigning the planner.
2. The primary benchmark is vision-only, with no level identity, asset-derived world data, known solution or future observations supplied to the planner.
3. Maintain numerical geometry and qualitative relationships simultaneously.
4. Separate strategic objectives, tactical candidate generation and control execution.
5. Use simulation only when the predicted information is worth its compute cost.
6. Reconstruct and replan after every observed action.
7. Store facts separately from uncertain inferences and model predictions.
8. Learn transferable physical interactions, not level-specific shortcuts.
9. Do not silently introduce oracle information, hardcoded successful sequences or fake benchmark results.
10. Distinguish performance in the campaign from competition score maximization.

## 4. System architecture

```mermaid
flowchart TD
    A[Authorized game adapter] --> B[Existing perception and tracking]
    B --> C[Probabilistic world model]
    C --> D[Shared reasoning blackboard]
    D <--> E[Structural and symbolic reasoning]
    D <--> F[Specialized strategy generators]
    D <--> G[Learned action evaluator]
    D <--> H[Selective physics model]
    D <--> I[Multi-shot search]
    D --> J[Meta-controller and action selection]
    J --> K[Existing trajectory and execution controller]
    K --> A
    A --> L[Outcome monitoring and diagnosis]
    L --> D
    L --> M[Experience and calibration store]
    M --> G
    M --> H
    M --> J
```

### 4.1 World representation

For every observed object store a persistent identifier, class distribution, geometry (polygon/oriented bounding box), center, rotation, estimated damage, material, visibility, confidence and motion status. Record terrain, slingshot pose, camera transform, current bird, known remaining birds, score and observation timestamp.

Maintain typed, confidence-weighted relations: support, contact, containment, protection, obstruction, accessibility, possible falling/rolling interaction, possible explosion influence and structural membership. Relations are inferred, not guaranteed facts. Maintain alternatives when occlusion or ambiguous geometry makes a unique scene unreliable.

All perception-derived values must carry provenance and uncertainty. Initial calibration can use authorized observations in development; test-time planners may only use information exposed by the selected benchmark adapter.

### 4.2 Shared reasoning blackboard

The blackboard stores the current observation, scene hypotheses, objective proposals, action candidates, predicted outcomes, confidence, search traces and actual outcomes. Each module publishes typed outputs with evidence, costs and model versions. Updates invalidate stale predictions when world revision changes.

A meta-controller chooses which modules to invoke based on scene complexity, candidate confidence, remaining inventory, prior failures and wall-clock budget. Bound all work and retain a feasible fallback action. Start with a deterministic scheduler; learn routing only after collecting reliable comparative data.

### 4.3 Agent interface

```python
class Agent(Protocol):
    def reset(self, context: EpisodeContext) -> None: ...
    def plan(self, state: WorldState, budget: ComputeBudget) -> ShotDecision: ...
    def observe(self, transition: Transition) -> None: ...

class Predictor(Protocol):
    def predict(self, state: WorldState, action: ShotAction,
                budget: ComputeBudget) -> OutcomeDistribution: ...
```

A shot includes pull/release parameters, ability activation policy or time, bird type and optional target reference. A decision includes expected outcome, uncertainty, candidate provenance, rationale and consumed computation. A transition contains before/after observations, actual action, execution status, score delta, remaining inventory, terminal status and prediction errors.

All planners receive identical data and budget contracts. Episode history is reset between independent test episodes; global model updates are disabled during frozen evaluation.

---

## 5. Research and implementation modules

| ID | Inspiration | Implementation | Proposed advancement |
|---|---|---|---|
| R01 | DataLab | Support/contact graph | Confidence-weighted dependencies and redundant support reasoning |
| R02 | BamBirds | Symbolic inference | Alternative hypotheses and causal subgoals |
| R03 | DataLab/Eagle | Strategy generators | Diverse, bird-aware candidates and geometric feasibility |
| R04 | Existing YEET | Ballistics and execution | Adaptive launch/ability calibration and explicit feedback |
| R05 | Eagle | XGBoost utility | Terminal score, completion and three-star probability |
| R06 | SimbaDD / physical reasoning research | Headless generic rigid-body model | Selective stochastic simulation and fidelity tiers |
| R07 | BamBirds | Persistent search and lookahead | Beam search with online replanning |
| R08 | Agent X | Utility-weighted sampling | Adaptive exploration with failure-aware alternatives |
| R09 | Beau Rivage | Strategy bandit | Contextual routing and compute allocation |
| R10 | Restart research | Restart decisions | Expected benefit versus continuation cost |
| R11 | Research extension | Failure diagnosis | Ranked causal explanations and calibration updates |
| R12 | Research extension | Hybrid orchestration | Dynamic blackboard with bounded search |

### R01–R03: Structural and symbolic reasoning

Identify connected structures, support paths, redundant supports, unsupported components, protective barriers and reachable targets. Propose objectives such as removing support, exposing a target, inducing a chain interaction or preserving an opportunity for a later bird.

Counterfactual analysis estimates what changes if a particular object is removed or displaced. Graph centrality alone does not prove collapse; validate contact geometry, load paths and alternative supports. Generate diverse shot candidates for each strategic objective, then reject impossible trajectories and deduplicate near-equivalent actions.

### R04: Precision and control

Retain the existing ballistics solver and controller if regression tests support doing so. Verify bird inventory, launch, ability activation, observed flight, settling, results screen and restart transitions. Separate command delivery from confirmed physical effect. Record actual action parameters, not merely the requested parameters. Handle timeouts, focus loss, popups and uncertain state conservatively.

### R05: Learned action utility

Start with XGBoost or LightGBM on engineered features: current and remaining bird types, target type/material, accessibility, distance, impact geometry, estimated energy, support dependencies, predicted affected objects, uncertainty and prior attempts (only within the current episode where allowed).

Train separate outputs for immediate score gain, pigs eliminated, probability of successful completion, normalized final score, and probability of three stars when labels are available. Record action selection bias; do not treat every untried action as a negative example. Use grouped level-family splits, calibrated probabilities, appropriate uncertainty intervals, and compare against hand-tuned utility. Retrain offline from collected trajectories and promote models only after validation.

### R06: Selective physical prediction

Build a headless generic 2D rigid-body environment using C++ and a licensed physics library such as Box2D; use original procedural test structures, not copied game levels. Infer physical parameters from authorized gameplay observations and retain uncertainty ranges. Candidate effects are predictions, not exact simulation of the commercial engine.

Fidelity levels:
- F0: analytical trajectory/first contact.
- F1: qualitative force and support reasoning.
- F2: bounded numerical evaluation of local physical interactions.
- F3: repeated rollouts with perturbed geometry, material properties and execution parameters.

Use early termination, reusable immutable scene inputs, batching and CPU parallelism. Measure accuracy of first contact, ranking of candidates, observed structural changes, score prediction and probability calibration against real transitions. A simulation is not useful merely because it runs fast or matches synthetic results.

### R07: Multi-shot planning

Begin with beam search and receding-horizon execution. Expand only plausible actions, retaining diverse objective families and uncertainty estimates. Search at least a two-shot horizon where resources permit; extend only when evidence justifies the cost. Execute the first action, observe the new state and replan rather than blindly committing to a predicted sequence.

Later compare progressive-widening MCTS with beam search under identical compute budgets. MCTS should operate only where the world model is reliable enough; maintain a qualitative fallback. Cache results by world revision, action and model version, not merely by level name.

### R08: Exploration

Agent X describes a tunable sampling distribution over nonnegative action utilities:

**P(a_i) = Q(a_i)^k / sum_j Q(a_j)^k**

For positive utility weights, k = 0 gives uniform selection; larger k concentrates probability on the strongest actions. This is the utility-power sampling variant described by Agent X, not a claim that it is ordinary Bayesian posterior Thompson sampling.

Implement deterministic greedy, epsilon-greedy, power sampling and (where a genuine posterior is available) Thompson sampling as separate baselines. Filter invalid actions before sampling; handle zero weights, ties, numerical stability and reproducible seeds. Tune k on validation data. Increase exploration when plausible alternatives have been overlooked or predictions conflict with observations; avoid repeating unchanged failed branches.

### R09–R10: Meta-controller and retries

Select strategy families and compute budgets using uncertainty, difficulty, history, expected utility and remaining time. Begin with explicit routing rules; compare contextual bandits only when sufficient training data exists. Avoid unconditional use of complex methods on easy levels.

Restart when expected utility of restarting minus its cost beats expected utility of continuing, with conservative thresholds and a retry budget. A low-scoring setup shot may be intentional. A search tree records meaningful failed sequences and changes approach instead of replaying identical actions indefinitely.

### R11–R12: Diagnosis and adaptation

Compare predicted and observed first contact, flight, ability effect, object motion, structural changes and score. Rank alternative explanations (missed target, obstruction, activation timing, incorrect material prior, occlusion, model mismatch). Update only the model responsible when evidence is sufficient; keep ambiguous explanations and avoid overconfident updates.

Blackboard scheduling uses explicit module budgets, stable interfaces and versioned outputs. Start simple; avoid creating distributed complexity or a large framework before baseline benefits are demonstrated.

---

## 6. Objective functions

Campaign mode prioritizes successful three-star completion, with a configurable retry budget. For positive normalized terms, a candidate score can be:

**J(a) = w3 P(three stars | a) + ww P(win | a) + ws E[normalized terminal score | a] - wr risk(a) - wc cost(a)**

Use terminal outcomes rather than intermediate destruction as the primary objective. Include actual game scoring/unused-bird rewards only when verified for the adapter. If the three-star threshold is unavailable, optimize terminal score and verify stars from the result screen. Tune weights on validation data, not test levels.

Competition mode prioritizes expected additional credited score per unit wall-clock time across levels, subject to the official interface and rules. It is a distinct objective; no assumption that maximizing stars maximizes tournament placement.

---

## 7. Research variants and experiments

| Variant | Change | Hypothesis |
|---|---|---|
| V0 | Frozen existing YEET | Establish reproducible baseline |
| V1 | + structural graph | Better target choice and indirect effects |
| V2 | + symbolic objectives | More useful diverse actions |
| V3 | + adaptive exploration | Fewer repeated failures |
| V4 | + learned utility | Better outcome ranking |
| V5 | + selective physics | Improved physical predictions and decisions |
| V6 | + multi-shot search | Better performance on deceptive levels |
| V7 | + diagnosis/restarts | Better success within time/retry budget |
| V8 | + adaptive routing | Better compute allocation and score |

Maintain ablation switches for all modules. Test each change against V0 and the preceding variant. Also compare isolated planners (symbolic-only, physics-only, learned-ranker-only) to identify interactions. Failed experiments remain documented instead of being quietly discarded. No module is promoted just because it seems sophisticated.

### 7.1 Data and benchmark protocol

- Development: known levels and authorized observations; tune and debug here.
- Validation: held-out level families for model selection and parameter tuning.
- Blind test: levels not used for training, calibration or tuning; no solution cache.
- Original procedural microtasks: independently generated stable structures and generic physical interactions.
- Deceptive scenarios: multi-step objectives where local score is misleading.
- Stress scenarios: occlusion, unusual shapes, camera changes and tight inventory.

Keep oracle-state diagnostics separate from vision-only evaluation. Use a frozen manifest, environment version, test split hash, seeds and run configs. Avoid leakage from near-duplicate layouts, repeated attempts or training labels. Compare agents on the same environment, hardware, wall-clock budget and permitted observations. Record timeouts and crashes as outcomes, not exclusions. Report both first-attempt and retry results. Use paired bootstrap confidence intervals across level families where sample size permits.

### 7.2 Metrics

| Metric | Meaning |
|---|---|
| First-attempt win rate | Zero-shot task completion |
| First-attempt three-star rate | Zero-shot high-quality completion |
| Three-star rate within K attempts | Autonomous improvement within budget |
| Normalized terminal score | Solution quality across levels |
| Competition score per minute | Time-constrained aggregate effectiveness |
| Planning p50/p95 latency | Compute efficiency |
| End-to-end episode duration | True gameplay cost |
| Action/ability execution reliability | Requested versus confirmed action |
| Candidate ranking and calibration | Simulator/ranker reliability |
| False restart rate | Premature abandonment of solvable states |
| Human interventions, crashes/timeouts | Autonomy and reliability |

Publish raw per-level results and confidence intervals, not just a composite leaderboard. Record CPU/GPU utilization, memory and model version. Provisional targets (not achieved results): zero human interventions in normal supported gameplay, at least 95% three-star rate on the held-out supported suite within ten attempts, and measurable improvement over V0 on both first-attempt completion and score under equal budgets. Eventual campaign goal: every supported level three-starred. No guarantee of universal solvability.

---

## 8. Proposed engineering layout

Adapt this logical layout to the actual repository after inspection; do not rename working code merely to match it.

```text
YEET/
  core/                 # existing perception, control, ballistics
  world/                # observations, geometry, scene graphs
  reasoning/            # structural, symbolic, causal
  strategies/           # specialized candidate generators
  evaluation/           # heuristic and learned utilities
  physics/              # generic model, calibration, uncertainty
  planning/             # greedy, beam, MCTS, exploration
  adaptation/           # failures, retries, parameter updates
  agents/               # baseline and hybrid variants
  environments/         # authorized PC, competition, synthetic, replay
  training/             # grouped datasets, training, model registry
  benchmarks/           # manifests, runners, ablations, reports
  research/             # hypotheses, paper notes, experiment logs
  tests/
  Research.md
```

Preferred stack: Python (orchestrator, perception, ML), C++20 (hot simulation loops), pybind11 (optional native bindings), PyTorch (existing learned perception and later residual models), XGBoost/LightGBM, SQLite/Parquet for versioned experience, pytest and existing native test framework. First verify repository dependencies, licensing, API compatibility and Python environment. Prefer CPU parallel simulation on the existing i5, with the RTX 4050 reserved for suitable learned models. Profile before accelerating; keep within 16 GB RAM. Do not introduce a heavy RL stack until the hybrid baseline is mature.

## 9. Phased implementation plan

| Phase | Estimated effort | Exit condition |
|---|---|---|
| 0. Audit and freeze | 2–3 days | Existing tests, baseline live/replay runs, known limits and common interface documented |
| 1. World and structural reasoning | 3–5 days | Geometry/relationship tests and feedback on real observations |
| 2. Strategy/exploration | 2–3 days | Candidate diversity and reproducible adaptive sampling measured |
| 3. Learned utility | 3–5 days | Held-out prediction/ranking and calibration reports |
| 4. Physics | 5–10 days | Generic microtasks, validation against actual observation pairs, documented limitations |
| 5. Multi-shot planning | 4–7 days | Budgeted beam/MCTS comparison and replan correctness |
| 6. Diagnosis and retries | 3–5 days | Autonomous recovery, divergence diagnosis and restart tests |
| 7. Hybrid routing and benchmark | 5–7 days | Frozen test report, ablations, reproducible configuration and release decision |

These are aggressive estimates, not commitments. Live validation and data collection may extend the schedule substantially. Start with a small reproducible suite before scaling. Do not bypass phase gates to meet a date.

## 10. Implementation guardrails

- Audit current actual code/tests and user-owned assets before changing anything. The previous reported 5,258 passing tests and mixed-bird outcomes are historical checkpoints, not a new audit.
- Keep existing behavior accessible through a baseline planner flag. Do not rewrite working capture, inventory, tracking or execution unnecessarily.
- Add unit tests for graph inference, collision/trajectory checks, sampling, budget cutoffs, invalidation, score evaluation and state transitions.
- Add replay integration tests and live smoke tests. Tests passing does not prove successful gameplay.
- Record command delivery, actual effect, score and star verification separately.
- Never hardcode test level solutions or read hidden level state in vision-only evaluation.
- Do not copy protected game assets, level designs or reconstruct the commercial game; use authorized game inputs and original generic test scenarios.
- Review source licenses before code reuse. BamBirds publicly lists GPL-2.0. Prefer independent implementations of research concepts; retain required notices and comply with applicable licenses.
- Don't claim a module is implemented until working code and tests exist; don't claim a performance improvement until benchmark results exist.
- Store reproducible configurations, seeds, datasets, model hashes, hardware and raw logs with each experiment.
- Use bounded retries, compute deadlines and safe stop mechanisms. If perception or game state is uncertain, recover or stop rather than pretending execution succeeded.

## 11. Repository and paper references

### Winner and comparison implementations

- BamBirds (2022): https://github.com/dwolter/BamBirds
- BamBirds 2019 release: https://github.com/dwolter/BamBirds/releases/tag/BamBirds_2019
- Agent X release: https://github.com/dwolter/BamBirds/releases/tag/v21-AgentX
- Eagle's Wing: https://github.com/heartyguy/AI-AngryBird-Eagle-Wing
- Eagle's Wing developer guide: https://github.com/heartyguy/AI-AngryBird-Eagle-Wing/blob/master/docs/developerguide.md
- DataLab Birds: https://gitlab.fit.cvut.cz/spetlrad/angry-birds-ai (access may require authorization)
- SimbaDD: https://github.com/iccl-lab/aibirds-simbaDD-2019
- Angry-HEX (additional logical reasoning reference): https://demacs-unical.github.io/Angry-HEX/
- Official source directory: https://www.aibirds.org/angry-birds-ai-competition/source-code/

### Reading order

1. Wolter, Haase, Kirsch — *AI Birds: Obstacles for Reaching Human-Level Performance and a New Role for Qualitative Reasoning* (2023). https://staff.fnwi.uva.nl/b.bredeweg/QR2023/pdf/03Wolter.pdf
2. Lutalo — *Agent X: Improving Exploration vs Exploitation in the State of the Art Angry Birds AI* (2022). https://ieee-cog.org/2022/assets/papers/paper_100.pdf
3. Borovička, Špetlík, Rymeš — *DataLab Birds Angry Birds AI* (2014). https://aibirds.org/2014-papers/datalab-birds.pdf
4. Haase, Wolter — *Behind the Corner: Using Qualitative Reasoning for Solving Angry Birds* (2021). https://www.qrg.northwestern.edu/qr2021/papers/QR2021_HaaseWolter.pdf
5. Stephenson, Renz — *Deceptive Angry Birds: Towards Smarter Game-Playing Agents* (2018). https://users.cecs.anu.edu.au/~jrenz/papers/stephenson-renz-fdg18.pdf
6. Renz et al. — *Angry Birds as a Challenge for Artificial Intelligence* (2016). https://users.cecs.anu.edu.au/~jrenz/papers/renz-etal-aaai16.pdf
7. Liu et al. — *Using Restart Heuristics to Improve Agent Performance in Angry Birds* (2019). https://arxiv.org/abs/1905.12877
8. Shperberg, Shimony, Yehezkel — *Algorithm Selection in Optimization and Application to Angry Birds* (2019). https://cdn.aaai.org/ojs/3508/3508-40-6557-1-10-20190619.pdf

Official archive: https://www.aibirds.org/past-competitions/  
Historical benchmarks: https://aibirds.org/benchmarks/  
Planned 2027 competition: https://aibirds.org/angry-birds-ai-competition/about-the-competition/ (technical details and rules subject to later announcement).

## 12. Final recommendation

Build YEET v2 around the BamBirds–Agent X lineage: structural and symbolic strategy generation, calibrated action utility, adaptive exploration and persistent search. Introduce selective probabilistic physics and multi-shot reasoning as independently benchmarked improvements. Keep deep RL, GNN world models and differentiable physics as secondary research directions after this foundation is validated.

**Definition of scientific success:** an independently reproducible held-out evaluation demonstrating meaningful improvements over the frozen YEET baseline, with honest uncertainty and failure reporting. Competition-winning historical methods inform the design; they do not prove our implementation will win or always reach three stars.

No historical agent was executed and no current YEET source audit was performed in preparing this specification. The next implementation task is Phase 0.
