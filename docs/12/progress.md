# Page 1 Campaign, Terrain, Aim Correction and v1.0

**Date:** December 26, 2026
**Project:** YEET
**Status:** Version 1.0.0

## 1. Objectives

- Win a mixed-bird level and test multi-level campaigns live.
- Survey the first page of Poached Eggs unattended.
- Fix failures found on the way, offline first.
- Freeze a baseline for the research phase.

## 2. Results

17 of the 19 levels tried are won, five with three stars. Level
1-19, the mixed-bird level lost in all Day 17 trials, was won with
three stars using two birds. 1-7 and 1-16 are not won. 1-20 and
1-21 are untested.

Per-level scores are in the [v1 baseline](../research/BASELINE_V1.md).

## 3. Perception

| Failure | Correction |
|---|---|
| Hills were invisible to the planner | Brown hill regions become solid obstacles |
| Toppled pigs were missed | Turned views, at least four must agree |
| A platform lattice was read as a blue bird | Blue birds outside the pouch need blue plumage |
| Loaded blue bird box sat on the fork | Box is centred on the plumage |
| Birds queued below a raised slingshot were missed | Wider vertical queue limit |
| A bird seen once blocked the count after it left | Departed-track rule covers single sightings |

The first plumage rule removed a real loaded bird on 1-13. The
slingshot pouch is now exempt.

## 4. Planning

- Blocks and hills on the path to a pig have a breach cost, which
  gives shots that can still reach a pig a bounded bonus.
- Retries replay the productive opening of an earlier attempt and
  change the shot that failed.
- After a win, only openings that could finish with fewer birds are
  replayed.
- Chuck's dash needs a predicted gain of at least 100 points, and
  cannot replace a direct pig hit unless it is worth another pig.
  Of the recorded dashes, 14 were below that gain and none of those
  killed a pig.

## 5. Aim Correction

After each shot the agent finds the game's dotted trail and compares
it with the planned path. Later shots on that level are turned by the
angle, within 2 degrees, that best fits the last six measured flights.

The gain is shown on recordings. Only two corrected live shots could
be measured: one was 1.5 px worse and one was unchanged.

## 6. Campaigns

- `--unattended` restarts a level after an unconfirmed attempt and
  skips a level when its attempts run out.
- The in-level restart button is recognized.
- Resume, `Ctrl+C` and stopping on lost focus were all used live.

## 7. Command

`yeet play` runs a campaign and `yeet plan` plans one shot without
firing. Both start the existing scripts.

## 8. Ability Support

| Bird | Prediction | Input sent live | Effect verified live | v1 status |
|---|---|---:|---:|---|
| Red | Ordinary flight | - | - | Live validated |
| Blues | Calibrated from recordings | 25 | 25 | Live validated |
| Chuck | Calibrated from recordings | 20 | 11 | Live validated, partly verified |
| Matilda | Provisional | Earlier trials | No check exists | Experimental |
| Bomb, Hal, Bubbles, Stella | Provisional | Never | No | Experimental |
| Terence | Ordinary flight | Never | - | Unverified |

Counts cover the page 1 campaign. An unverified dash means the
speed-up was not confirmed by tracking, not that it failed.

## 9. Known Limitations

- Planning considers one shot at a time.
- The bird is assumed to stop at its first contact.
- Falling, rolling and toppling structures are poorly predicted.
- Shots are not chosen for expected score or stars.
- Launch calibration covers one window size and input scale.
- Clicking another window stops a campaign.

## 10. Release Checklist

- [x] Mixed-bird victory
- [x] Victory screen, score and stars in mixed-bird play
- [x] Live resume, level advance and `Ctrl+C`
- [x] Live multi-level campaign
- [x] Working `yeet` command and version 1.0.0
- [x] Baseline for research
- [ ] Calibrate Matilda, Bomb, Hal, Bubbles and Stella
- [ ] Win 1-7 and 1-16; try 1-20 and 1-21
