# YEET

**Yet Another Engine for Estimating Trajectories.** Can AI play Angry Birds better than me?

YEET plays the real Angry Birds game. It looks at the screen, builds a model of the level, plans a shot with calibrated physics, drags the slingshot with a virtual mouse, and watches what happens. It does not read game memory and does not modify the game.

![YEET winning Poached Eggs 1-19 with three stars](docs/media/demo.gif)

[Watch the full demo](docs/media/demo.mp4) (65 seconds, three levels). It is assembled from screenshots the agent saved during its own wins; flights are shown at half speed and waiting time is cut.

Its current results and limits are in [Status](#status).

## How it works

```
screen capture ─► perception ─► world state ─► planning ─► launch ─► flight tracking
      ▲                                                                   │
      └──────── outcome, inventory and score recognition ◄── ability tap ◄┘
```

| Package | Responsibility |
|---|---|
| `yeet.capture` | Window discovery, focus checks and Wayland screenshots |
| `yeet.vision` | Classical and learned detection, terrain, score, stars and game state |
| `yeet.world` | Birds, pigs, blocks, abilities, identity and persistent world state |
| `yeet.physics` | Ballistics, launch models, collision, damage, support graphs and abilities |
| `yeet.planning` | Trajectory search, ranking, ability timing, split search and retry memory |
| `yeet.control` | Mouse input, inventory consensus, ability activation and campaign decisions |
| `yeet.ml` | Neural network components and the learned detector's data pipeline |

`yeet play` starts `scripts/autoplay.py` and `yeet plan` starts `scripts/play_level.py`. `autoplay.py` runs a campaign and starts one `play_level.py` worker per shot, so a crashed shot cannot corrupt campaign state.

## Requirements

- Linux with Hyprland, `grim` and `ydotool`
- Angry Birds running under Wine, in a 1380×790 window (1840×1053 captured)
- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- An NVIDIA GPU for the learned detector

## Setup

```bash
uv sync
uv run pytest
```

Some data is kept out of Git and has to be supplied locally:

| Path | Contents | Needed for |
|---|---|---|
| `data/calibration/*.json` | Gravity, launch and position models | Planning |
| `data/templates/` | Game state and button templates (tracked) | Game state |
| `data/assets/game_sprites/` | Sprites extracted from your own game copy | Refined perception |
| `models/center_detector/` | Learned detector checkpoint | Routed perception |
| `data/ml-env/` | Separate PyTorch environment for the detector worker | Routed perception |

## Playing

Open a level so that it is fresh, keep the game in front, and leave the mouse alone.

```bash
# one level, up to ten attempts, aiming for three stars
uv run yeet play --output data/gameplay/run_01

# five levels, moving on after any win
uv run yeet play --output data/gameplay/run_02 --levels 5 --target-stars 1

# continue an interrupted campaign after reopening its level
uv run yeet play --output data/gameplay/run_02 --levels 5 --resume

# plan a shot without firing
uv run yeet plan --output data/gameplay/dry_01
```

Paths are relative to the project directory. Press `Ctrl+C` to stop; clicking another window also stops the campaign. Progress is saved after every shot in `history.json`, next to a report and screenshots for each shot.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--levels` | 1 | Levels in the campaign |
| `--target-stars` | 3 | Stars needed before advancing |
| `--max-attempts` | 10 | New attempts per level |
| `--max-shots` | 8 | Shots per attempt |
| `--resume` | off | Continue the campaign in `--output` |
| `--unattended` | off | Restart after unconfirmed attempts and skip levels that run out of attempts |
| `--seed-history` | none | Reuse experience from another campaign |
| `--profile` | `full` | `full` enables everything; `environment` uses only your variables |

### Environment variables

These override the `full` profile, which both `yeet` commands use. Running `scripts/play_level.py` directly uses only your variables.

| Variable | Values | Meaning |
|---|---|---|
| `YEET_REFINED_PERCEPTION` | 0, 1 | Refined classical perception |
| `YEET_ROUTED_PERCEPTION` | 0, 1 | Learned detector worker |
| `YEET_STANDARD_ABILITIES` | 0, 1 | Mark standard ability profiles as verified |
| `YEET_ABILITY_MODE` | `standard`, `shadow`, `experimental` | Ignore, only predict, or tap abilities |
| `YEET_ACTIVE_PERCEPTION` | 0, 1 | Zoom in to inspect uncertain pigs |
| `YEET_DYNAMIC_MODE` | `off`, `observe`, `select` | Rigid-body reranking, experimental |
| `YEET_DYNAMIC_SHORTLIST` | number, default 5 | Shots passed to rigid-body reranking |
| `YDOTOOL_SOCKET` | path | Input daemon socket |

## Safety

- A shot needs a focused game, a matching scene, a playing state and a confirmed bird count.
- A worker that refuses before dragging may retry twice. Once a drag starts, the shot is never retried automatically.
- Sending an ability tap and seeing its effect are recorded separately.

## Calibration

```bash
uv run python scripts/record_launch.py --help
uv run python scripts/expand_launch_dataset.py --help
```

Launch samples produce `launch_model.json`; recorded flights produce `physics.json`. Mouse positions are rounded to whole device units (2.67 image pixels), and the planner predicts the rounded shot.

## Testing

```bash
uv run pytest
uv run ruff check .
```

`tests/fixtures/` holds measurements from recorded live flights, so the split model is checked against real trails.

## Status

Version 1.0.0. On the first page of Poached Eggs, YEET has won 17 of the 19 levels it tried, five with three stars. These are the levels it was developed on, so they do not show how it plays unseen ones.

| Result | Levels |
|---|---|
| Three stars | 1-1, 1-11, 1-12, 1-15, 1-19 |
| Two stars | 1-3, 1-4, 1-5, 1-6, 1-10, 1-14, 1-17, 1-18 |
| One star | 1-2, 1-8, 1-9, 1-13 |
| Not won | 1-7, 1-16 |
| Untested | 1-20, 1-21 |

| Capability | State |
|---|---|
| Unattended multi-level campaigns, retries and resume | Live validated |
| Victory, defeat, score and star recognition | Live validated |
| Mixed-bird play | Live validated on 1-19 |
| Aiming | Live validated, median 5.0 px from plan over 150 shots |
| Aim correction between shots | Validated on recordings, barely tested live |
| Red, and Blues split | Live validated |
| Chuck dash | Live validated, effect confirmed on 11 of 20 dashes |
| Matilda egg drop | Experimental, effect unverified |
| Bomb, Hal, Bubbles, Stella abilities | Experimental, never fired live |

The main weakness is strategy. YEET plans one shot at a time, does not model what happens after the bird's first contact well, and does not aim for a high score.

## Documentation

- [v1.0 baseline](docs/research/BASELINE_V1.md): results, benchmarks, limits and failed experiments
- [Research plan](Research.md): the next phase
- [Day 18 progress](docs/12/progress.md): the latest development stage

Each earlier stage has a progress report, benchmarks and a study of the methods in `docs/`.
