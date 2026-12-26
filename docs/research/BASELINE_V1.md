# YEET v1.0 Baseline

**Date:** December 26, 2026
**Version:** 1.0.0, Git tag `v1.0`
**Role:** Frozen variant V0 in [Research.md](../../Research.md)

## 1. How to Read These Results

- All levels here are **development levels**. Failures on them were
  used to improve the agent, so they do not measure performance on
  unseen levels.
- The code changed during the campaign. Attempts on one level may
  use different versions, and retries mix learning with bug fixes.
- v1.0 has not been run on the whole page as a single fixed version.
  A fair comparison should first rerun v1.0 with equal budgets.
- Pages 2 and 3 have not been played by the agent and are reserved
  for held-out evaluation. 1-20 and 1-21 are untested.

## 2. Gameplay Results

Poached Eggs page 1, three attempts per level and session, six shots
per attempt. 1-19 comes from an earlier run, the rest from one
campaign.

| Level | Best stars | Best score | Birds used | Attempt 1 | First finished attempt |
|---|---:|---:|---:|---|---|
| 1-1 | 3 | 32,110 | 1 | Won, 1★ | Won, 1★ |
| 1-2 | 1 | 42,160 | 3 | Stopped | Won, 1★ |
| 1-3 | 2 | 40,520 | 1 | Won, 2★ | Won, 2★ |
| 1-4 | 2 | 27,580 | 2 | Stopped | Won, 2★ |
| 1-5 | 2 | 61,870 | 1 | Lost | Lost |
| 1-6 | 2 | 34,610 | 2 | Won, 1★ | Won, 1★ |
| 1-7 | 0 | - | - | Lost | Lost |
| 1-8 | 1 | 24,650 | 4 | Lost | Lost |
| 1-9 | 1 | 35,650 | 3 | Won, 1★ | Won, 1★ |
| 1-10 | 2 | 40,890 | 4 | Stopped | Won, 2★ |
| 1-11 | 3 | 57,140 | 1 | Won, 1★ | Won, 1★ |
| 1-12 | 3 | 47,950 | 2 | Won, 3★ | Won, 3★ |
| 1-13 | 1 | 21,710 | 4 | Stopped | Won, 1★ |
| 1-14 | 2 | 65,630 | 2 | Stopped | Won, 1★ |
| 1-15 | 3 | 48,470 | 2 | Lost | Lost |
| 1-16 | 0 | - | - | Lost | Lost |
| 1-17 | 2 | 52,730 | 2 | Won, 2★ | Won, 2★ |
| 1-18 | 2 | 43,010 | 4 | Interrupted before a shot | Won, 2★ |
| 1-19 | 3 | 35,150 | 2 | Separate run | Separate run |
| 1-20 | Untested | - | - | - | - |
| 1-21 | Untested | - | - | - | - |

"Stopped" means the agent refused to continue because it could not
confirm a launch, the bird count or the scene.

| Measure | Result |
|---|---:|
| Levels won | 17 of 19 |
| Levels with three stars | 5 of 19 |
| Campaign attempt 1 wins | 7 of 18 |
| Campaign attempt 1 three-star wins | 1 of 18 |
| First finished attempt wins | 13 of 18 |
| Campaign levels won after all retries | 16 of 18 |
| Campaign levels with three stars after all retries | 4 of 18 |

The campaign had 68 attempts: 32 wins, 12 defeats, 21 stops and three
interruptions. 1-18 still had attempts left when the game lost focus.

Before its win, 1-19 was played in eight Day 17 attempts and one
later attempt without a victory. Some page 1 levels were also played
in earlier development runs.

## 3. Perception

| Measure | Result |
|---|---:|
| Shots fired | 155 |
| Workers that refused or failed before finishing | 29 of 184 |
| Post-shot bird counts consistent, where compared | 101 of 102 |

| Reason for refusal | Count |
|---|---:|
| Initial bird count uncertain | 9 |
| Opening scene differs from the expected level | 6 |
| Scene changed after planning | 5 |
| Bird count differs from the previous shot | 5 |
| Loaded bird unverified | 3 |
| Game window not focused | 1 |

Many refusals came from defects fixed during the campaign. There is
no labelled detection accuracy for page 1. Earlier detector
measurements are in [docs/09](../09/benchmarks.md).

## 4. Trajectory

Median distance from the planned path without aim correction.

| Bird | Shots | Median (px) | p90 (px) | Within 5 px |
|---|---:|---:|---:|---:|
| Red | 93 | 4.0 | 9.6 | 63% |
| Blues | 31 | 6.9 | 9.2 | 19% |
| Chuck | 26 | 6.1 | 9.4 | 38% |
| All | 150 | 5.0 | 9.5 | 50% |

Aim correction lowers the median from 5.2 to 3.5 px over 128 recorded
shots, using only earlier shots on the same level. It was tuned on the
same recordings. Live evidence is two shots, one worse by 1.5 px and
one unchanged.

| Ability | Planned | Input sent | Effect verified |
|---|---:|---:|---:|
| Blues split | 27 | 25 | 25 |
| Chuck dash | 24 | 20 | 11 |

Other abilities are experimental. See
[ability support](../12/progress.md#8-ability-support).

## 5. Planning

| Stage | Median | p95 | Maximum |
|---|---:|---:|---:|
| Planning | 1.19 s | 3.95 s | 12.25 s |
| Complete worker | 55.8 s | 85.0 s | 110.5 s |

Worker time includes perception, flight, settling and confirmation.

Of 90 recorded shots without an ability tap, replayed through a
simple first-contact model:

| First contact | Shots | Killed at least one pig |
|---|---:|---:|
| Pig | 35 | 31 (89%) |
| Block or ground | 55 | 33 (60%) |

The planner predicted none of the 33 kills in the second row. Counting
near-identical replays once leaves 51 situations: 20 of 22 direct
hits and 19 of 29 others killed a pig.

## 6. Failure Categories

| Category | Example | State in v1.0 |
|---|---|---|
| Sheltered pig under stone | 1-7, 1-10 | Open, needs structural or multi-shot planning |
| Ability spoils a direct hit | 1-16 | Fixed after two and a half attempts; level still lost |
| Systematic aim offset | 1-16 | Correction added, barely tested live |
| No change of approach after a useless shot | 1-7, 1-16 | Partly handled by retry memory |
| Win with too many birds | 1-2, 1-8, 1-9, 1-13 | Open, score is not an objective |
| Unusual scene misread | 1-10, 1-13, 1-14 | Known cases fixed |
| Launch not confirmed | 1-2, 1-4, 1-10, 1-13 | Known causes fixed, attempt restarts |
| Desktop focus lost | 1-18 | By design, the campaign stops |

## 7. Planner Architecture

1. Perception produces birds, pigs, blocks, hills and the slingshot.
2. The view is normalized to a canonical camera scale.
3. A support graph links touching blocks and pigs.
4. Candidate launches come from target solutions and breach paths.
   Mouse rounding and aim correction are included in the prediction.
5. Each flight is checked up to its first contact.
6. Damage, falling blocks and secondary impacts are estimated.
7. Launches are ranked by one utility:

| Term | Points |
|---|---:|
| Pig eliminated | 5,000 |
| Level completed | 10,000 |
| Block destroyed | 500 |
| Fallen pig | 250 |
| Fallen block | 100 |
| Open path to a pig, when no kill is predicted | up to 2,000 |
| Grazing contact | -250 |
| Flight time, per second | -25 |

8. Ability timing is searched and kept only if it gains enough.
9. The best shot is fired and the scene is observed again.
10. Retries reuse productive openings and exclude failed shots.

Limitations:

- One-shot horizon, with no plan for the remaining birds.
- Deterministic, greedy selection, with no exploration or
  probability of success.
- No model of the bird after first contact, or of toppling, rolling
  or sliding.
- Structures on hills can be treated as already unsupported.
- Weights are hand-set. Score and stars are not predicted.

## 8. Unsuccessful and Inconclusive Experiments

None of these are enabled in v1.0.

| Experiment | Result | Verdict |
|---|---|---|
| Rigid-body reranking (`YEET_DYNAMIC_MODE`) | One early level's two kills predicted correctly, no evidence of better play | Inconclusive, off by default |
| Breach cost as a kill predictor | AUC 0.60 on 52 shots without a direct hit | Not predictive enough |
| Support graph fix for hills | Changed 1 of 29 predictions | Not installed |
| Toppling rule for tall blocks | Best AUC 0.57 on 55 shots; 60% base rate | Rejected |
| Learned outcome model | AUC 0.67 against 0.65 for the planner | Inconclusive |
| Distance from first contact to nearest pig | AUC 0.79 against 0.65 for the planner | Promising, too few shots |

The learned model was a regularized logistic regression on ten
features: direct hit, impact speed, distance to the nearest pig,
closest pass, steepness, block shape, missed contact, pig count, pigs
ahead and material crossed. It was tested by leaving one level out,
on the 29 distinct shots without a direct hit.

Its first result, AUC 0.72, was inflated by replayed copies of the
same shots. After removing them, the 90% bootstrap range of its lead
over the planner was -0.16 to 0.28. For the distance feature it was
-0.10 to 0.41. Both include zero.

Lessons for the research phase:

- Split by level and remove replays before scoring any model.
- Varied shots are worth more than repeated attempts.
- The recorded shots were chosen by this planner, so untried actions
  have unknown outcomes.

## 9. Held-Out Levels

- Pages 2 and 3 must not be used for tuning, calibration or training.
- No page 2 or 3 gameplay is part of the recorded campaigns above.
- The detector's real training images are 18 screenshots from early
  development runs and levels 7 to 12.
- `data/metadata/level_census_v1.json` was built from installed level
  files and includes later pages. Live play never reads it. It must
  stay out of planner and training inputs.

## 10. Environment

| Component | Version |
|---|---|
| CPU | Intel Core i5-13420H |
| GPU | NVIDIA RTX 4050 Laptop, 6 GB, driver 620.85.02 |
| Memory | 16 GB |
| System | CachyOS, Linux 7.4.0-2 |
| Desktop | Hyprland 0.57.2 |
| Wine | 11.23 |
| Python | 3.12.16 |
| uv | 0.14.0 |
| OpenCV, NumPy, SciPy, Numba | 5.1.0, 2.5.5, 1.18.1, 0.68.1 |
| Detector environment | PyTorch 2.16.0+cu132, torchvision 0.29.2+cu132 |
| Game window | 1380×790, captured at 1840×1053 |

| Artifact | SHA-256, first 16 digits |
|---|---|
| `models/center_detector/day12_adapted_v2/adapted.pt` | `7c5dbe2d09e2c1d5` |
| `data/calibration/launch_model.json` | `9b890c8c8d934d4a` |
| `data/calibration/launch_model_fine.json` | `0a4075f55dc007d2` |
| `data/calibration/physics.json` | `5e24308c411bddf3` |
| `data/gameplay/page1_v2/history.json` | `154339ed5bd74f3e` |
| `data/gameplay/day18_v2/history.json` | `ae89e091f71edc1d` |

Models, calibration and recordings are not in Git. They exist only on
the development machine and need a separate backup.

## 11. Reproducing

```bash
git checkout v1.0
uv sync

# regression suite
uv run pytest

# results, timing, refusals, abilities and launch error in this file
uv run python scripts/baseline_report.py data/gameplay/page1_v2/history.json
uv run python scripts/baseline_report.py data/gameplay/day18_v2/history.json --skip-aim

# new live run with the campaign's budget; open 1-1 first
uv run yeet play --output data/gameplay/baseline_v1 \
  --levels 21 --max-attempts 3 --max-shots 6 --unattended
```

The offline scripts, scenes and features behind section 8 are kept
locally in `data/research/v1_shot_outcomes/`. They are exploratory
and not part of the release.

The suite passes 5,417 tests.
