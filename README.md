# YEET

**Yet Another Engine for Estimating Trajectories.** Can AI play Angry Birds better than me?

YEET plays the real Angry Birds game. It looks at the screen, builds a model of the level, plans a shot with calibrated physics, drags the slingshot with a virtual mouse, and watches what happens. It does not read game memory and does not modify the game.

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

Entry points live in `scripts/`. `autoplay.py` runs a campaign and starts one `play_level.py` worker per shot, so a crashed shot cannot corrupt campaign state.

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
uv run python scripts/autoplay.py --output data/gameplay/run_01

# five levels, moving on after any win
uv run python scripts/autoplay.py --output data/gameplay/run_02 --levels 5 --target-stars 1

# continue an interrupted campaign after reopening its level
uv run python scripts/autoplay.py --output data/gameplay/run_02 --levels 5 --resume

# plan a shot without firing
uv run python scripts/play_level.py --output data/gameplay/dry_01
```

Press `Ctrl+C` to stop. Progress is saved after every shot in `history.json`, next to a report and screenshots for each shot.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--levels` | 1 | Levels in the campaign |
| `--target-stars` | 3 | Stars needed before advancing |
| `--max-attempts` | 10 | New attempts per level |
| `--max-shots` | 8 | Shots per attempt |
| `--resume` | off | Continue the campaign in `--output` |
| `--seed-history` | none | Reuse experience from another campaign |
| `--profile` | `full` | `full` enables everything; `environment` uses only your variables |

### Environment variables

These override the `full` profile. `play_level.py` reads them directly.

| Variable | Values | Meaning |
|---|---|---|
| `YEET_REFINED_PERCEPTION` | 0, 1 | Refined classical perception |
| `YEET_ROUTED_PERCEPTION` | 0, 1 | Learned detector worker |
| `YEET_STANDARD_ABILITIES` | 0, 1 | Mark standard ability profiles as verified |
| `YEET_ABILITY_MODE` | `standard`, `shadow`, `experimental` | Ignore, only predict, or tap abilities |
| `YEET_ACTIVE_PERCEPTION` | 0, 1 | Zoom in to inspect uncertain pigs |
| `YEET_DYNAMIC_MODE` | `off`, `observe`, `select` | Rigid-body reranking |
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

Not yet a 1.0 release. YEET plays mixed-bird levels unattended, but has not won one yet: 0 wins in 8 attempts on Poached Eggs 1-19.

| Capability | State |
|---|---|
| Aiming | Live validated, median 3.2 px from plan over 21 shots |
| Bird counting with mixed birds | Live validated, 21 of 21 shots |
| Defeat recognition and restart | Live validated |
| Blues split | Live validated |
| Chuck dash | Fired live; final speed model checked against recordings only |
| Matilda egg drop | Fired live, effect unverified |
| Bomb, Hal, Bubbles, Stella abilities | Implemented, never fired live |
| Resume, star targets, `Ctrl+C` handling | Tested offline only |
| Winning mixed-bird levels | Not achieved |

The main weakness is strategy: the planner favours breaking blocks near a pig but cannot plan several shots to open a path to it.

## Documentation

Each development stage has a progress report, benchmarks and a study of the methods in `docs/`. The latest is [Day 15–17](docs/11/progress.md).
