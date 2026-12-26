# Mixed-Bird Gameplay, Calibrated Splits and Resumable Campaigns

**Date:** December 25–26, 2026
**Project:** YEET
**Status:** Autonomous mixed-bird play works end to end; no mixed-bird victory yet

## 1. Objectives

- Complete mixed-bird gameplay started on Day 15.
- Correct the Blues split model from recorded flights.
- Find the source of repeatable aiming errors.
- Make campaigns resumable and star-targeted.
- Refuse uncertain shots without wasting birds.

## 2. Perception and Inventory

- Learned detection combines four shifted views, so a one-pixel
  camera change no longer loses birds or pigs.
- Pigs and boxes are confirmed across several frames.
- Knocked-over pigs, helmet pigs and ice against the sky are recovered.
- Overhead structures and disconnected blocks are planned around.
- Queue fragments, such as a bird's beak, no longer count as birds.

At small camera scales the classical detector sometimes boxed only
part of a loaded Chuck, and read that fragment as Bubbles. This
refused shots before launch and broke post-shot agreement in two
live runs.

- A classical loaded box is dropped when it is at most 35% of the
  area of a learned bird box and at least half inside it.
- If the planning frame still disagrees with every confirmation
  sample, the species those samples agree on is used.

All 5 misread recorded frames now give Chuck. Bird counts were
the same with the fix on and off.

The learned detector also read a rock pattern in the soil as a Blue,
which made a correct count of three look like four. Learned birds
more than half inside the segmented terrain are now dropped, as the
classical detector already did. Of 777 recorded bird boxes, the two
phantoms were fully inside terrain and all others below 20%.

## 3. Input Quantization

Repeated shots showed identical launch errors. The cause was the
mouse: `ydotool` positions round to 2.67 image pixels at the
current display scale.

`PullbackDelivery` reproduces that rounding. `DeliveredLaunchModel`
and `DeliveredPositionModel` apply it to every prediction, so
planning, ability timing and flight tracking all use the shot that
will actually be fired.

## 4. Blues Split

The provisional model rotated the outer birds by 12 degrees. Seven
recorded trails showed a constant perpendicular impulse of 82 px/s
and a 12 px spawn offset instead.

Split launches are now searched directly, looking for shots where
two or three birds reach the same pig despite tap timing error.

## 5. Chuck Dash

The provisional model multiplied speed by 1.50. Four clean recorded
dashes all ended near 692 px/s, whatever the speed before the tap,
so the dash now sets a fixed speed of 690 px/s.

Dash taps had been planned as early as 0.19 s, before tracking can
confirm a flight. The earliest tap is now 0.35 s, as for every
other ability.

A dash is now verified when two consecutive tracked steps after the
tap are at least 1.2 times faster than undashed flight. This check
and the fixed speed were added after the last live trial.

## 6. Shot Preference

When no pig can be eliminated, equal block shots now favour blocks
close to a pig. The bonus is smaller than one block's reward.
Ability shots receive the same bonus, so the two stay comparable.

## 7. Campaigns

| Feature | Behaviour |
|---|---|
| Target stars | Advance after a win with at least the chosen rating |
| Resume | Continue from `history.json` after reopening the level |
| Cancellation | `Ctrl+C` marks the attempt interrupted and saves |
| Refused shot | Retried at most twice if no drag has started |
| Lost focus | Stops, so the agent never takes the screen back |
| Input daemon | Checked before the campaign starts |

An unfinished level keeps its attempts, so excluded openings and
experience carry over. The opening scene check prevents resuming on
a different level.

## 8. Ability Support

| Bird | Recognized | Model basis | Input sent live | Effect verified live |
|---|---|---|---|---|
| Red, Terence | Yes | Ordinary flight | Not applicable | Not applicable |
| Chuck | Yes | Four recorded dashes | Yes | From recordings only |
| Blues | Yes | Seven recorded splits | Yes | Yes |
| Matilda | Yes | Provisional | Yes | No check exists |
| Bomb | Yes | Provisional | No | No |
| Hal | Yes | Provisional | No | No |
| Bubbles | Yes | Provisional | No | No |
| Stella | Yes | Provisional | No | No |

Shockwave and targeted dash are prediction models only. They are
never activated in gameplay.

When activation is unavailable or flight is unconfirmed, the bird
continues as an ordinary shot.

## 9. Live Results

All trials used Poached Eggs 1-19: one Blues, two Chucks and one Red
against a medium pig inside a wooden box. Fixes were made between
trials, so they are not one fixed version.

| Trial | Attempts | Shots | Ended by |
|---|---:|---:|---|
| v1 | 1 | 1 | Loaded bird misread, second shot refused |
| v2 | 2 | 5 | One defeat, then the game lost focus |
| v3 | 1 | 2 | Loaded bird misread after a shot |
| v4 | 1 | 1 | Rock pattern counted as a bird |
| v5 | 3 | 12 | Attempt limit, three defeats |

| Measure | Result |
|---|---:|
| Victories | 0 of 8 attempts |
| Defeats recognized | 4 of 4 |
| Correct bird count before launch | 21 of 21 shots |
| Splits tapped / verified | 7 / 6 |
| Dashes tapped | 5 |
| Refused shots retried without losing a bird | 1 of 1 |

Trial v5 ran 12 shots and three restarts without a perception or
input failure. It lost because the birds broke the top of the
structure and never reached the pig. The victory screen has not been
seen in a Day 17 trial.

## 10. Known Limitations

- Pull positions are limited to the 2.67 px input grid, so some
  targets have no accurate shot.
- Pig damage is a single threshold. It predicts that two split birds
  do not eliminate a large pig, although one recorded shot did.
- Impacts stop at the first obstacle. Birds breaking through several
  blocks are not modelled, apart from thin ice.
- Planning considers one shot at a time. There is no multi-shot
  lookahead.
- Launch calibration covers one window size and input scale.
- Matilda, Bomb, Hal, Bubbles and Stella effects are uncalibrated.
- Block shots are ranked by blocks broken and distance to the pig,
  not by whether they open a path to it. This is the main reason
  the boxed pig on 1-19 survives.

## 11. Release Checklist

- [x] Mixed-bird perception and inventory
- [x] Split and dash models from recordings
- [x] Delivered-pullback planning
- [x] Unattended multi-attempt play with restarts
- [ ] Mixed-bird victory
- [ ] Victory screen and star reading confirmed in mixed-bird play
- [ ] Live test of `--resume`, `--target-stars` advance and `Ctrl+C`
- [ ] Live multi-level campaign with mixed birds
- [ ] Calibrate Matilda, Bomb, Hal, Bubbles and Stella
- [ ] Replace the placeholder `yeet` command and set version 1.0
