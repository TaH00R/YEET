import argparse
import json
from collections import Counter, defaultdict
from math import cos, radians, sin
from pathlib import Path

import cv2
import numpy as np
from play_level import load_models

from yeet.capture.window import GameWindow
from yeet.control.aim_correction import TURNS, aim_errors, trail_points
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
    PullbackDelivery,
)
from yeet.control.coordinates import Point as InputPoint
from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


def attempt_outcome(attempt):
    result = attempt["result"] or {}

    return result.get("state") or attempt["status"], result.get("stars")


def executed(attempt):
    return [shot for shot in attempt["shots"] if shot.get("executed")]


def print_levels(levels):
    print("| Level | Best stars | Best score | Birds | Attempt 1 | First finished |")
    print("|---|---:|---:|---:|---|---|")
    first, finished = Counter(), Counter()

    for level in levels:
        attempts = level["attempts"]
        ended = [item for item in attempts if (item["result"] or {}).get("state")]
        wins = [item for item in ended if item["result"]["state"] == "victory"]
        best = max(wins, key=lambda item: item["result"]["score"] or 0, default=None)
        opening = attempt_outcome(attempts[0])
        complete = attempt_outcome(ended[0]) if ended else ("none", None)
        first[opening[0]] += 1
        finished[complete[0]] += 1
        names = [
            f"{state} {stars}★" if stars else state
            for state, stars in (opening, complete)
        ]
        print(
            f"| {level['index']} | {level['best_stars']} | {level['best_score'] or '-'}"
            f" | {len(executed(best)) if best else '-'} | {names[0]} | {names[1]} |"
        )

    print(f"\nAttempt 1: {dict(first)}\nFirst finished attempt: {dict(finished)}")


def print_execution(levels):
    attempts = [attempt for level in levels for attempt in level["attempts"]]
    shots = [shot for attempt in attempts for shot in attempt["shots"]]
    fired = [shot for shot in shots if shot.get("executed")]
    print(f"\nAttempts: {dict(Counter(attempt_outcome(item)[0] for item in attempts))}")
    print(f"Workers: {len(shots)}, shots fired: {len(fired)}")
    planning = [shot["planning_ms"] for shot in fired]
    seconds = [shot["worker_seconds"] for shot in shots]

    for name, values in (("Planning ms", planning), ("Worker s", seconds)):
        middle, high = np.percentile(values, (50, 95))
        print(f"{name}: median {middle:.1f}, p95 {high:.1f}, max {max(values):.1f}")

    abilities = defaultdict(Counter)

    for shot in fired:
        report = shot.get("ability_execution") or {}

        if report.get("ability"):
            counts = abilities[report["ability"]]
            counts["planned"] += 1
            counts["sent"] += report.get("activation_input_sent") is True
            counts["verified"] += report.get("activation_effect_verified") is True

    for name, counts in abilities.items():
        print(f"{name}: {dict(counts)}")

    print("Refusals:")

    for reason, count in Counter(
        (shot.get("worker_failure") or "unknown").split(";")[0]
        for shot in shots
        if shot.get("worker_error")
    ).most_common():
        print(f"  {count} {reason}")


def aim_error(report, models, window):
    folder = Path(report["output"])
    before, after = (
        cv2.imread(str(folder / f"{name}.png")) for name in ("before", "after")
    )
    gravity, launch, position = models
    width, height = report["resolution"]
    anchor, scale = Point(*report["anchor"]), report["slingshot_scale"]
    mapper = CoordinateMapper(
        window=window,
        frame_width=width,
        frame_height=height,
        calibration=InputCalibration(2.0, 2.0),
    )
    angle, distance = radians(report["shot"]["angle"]), report["shot"]["distance"]
    pullback = PullbackDelivery(mapper, InputPoint(anchor.x, anchor.y), scale)(
        Point(distance * cos(angle), distance * sin(angle))
    )
    press = (report.get("ability_execution") or {}).get("activation_press_interval")
    errors = aim_errors(
        trail_points(before, after),
        anchor,
        scale,
        Projectile(position.predict(pullback), launch.predict(pullback), gravity),
        until=press[0] if press else None,
    )

    return errors and errors[TURNS.index(0.0)]


def print_aim(levels, calibration, origin):
    gravity, launch, position, *_ = load_models(calibration)
    window = GameWindow(
        address="0x0",
        title="",
        x=origin[0],
        y=origin[1],
        width=1380,
        height=790,
        monitor=0,
        xwayland=True,
    )
    groups = defaultdict(list)

    for level in levels:
        for attempt in level["attempts"]:
            for report in executed(attempt):
                if "distance" not in (report.get("shot") or {}):
                    continue

                error = aim_error(report, (gravity, launch, position), window)

                if error is not None:
                    observation = (report.get("initial_inventory_consensus") or {}).get(
                        "observation"
                    ) or {}
                    groups[observation.get("loaded_species")].append(error)
                    groups["all"].append(error)

    print(
        "\n| Bird | Shots | Median px | p90 px | Within 5 px |\n|---|---:|---:|---:|---:|"
    )

    for name, values in sorted(groups.items(), key=lambda item: str(item[0])):
        middle, high = np.percentile(values, (50, 90))
        share = np.mean(np.array(values) < 5)
        print(f"| {name} | {len(values)} | {middle:.1f} | {high:.1f} | {share:.0%} |")


def main():
    parser = argparse.ArgumentParser(
        description="Summarize a recorded campaign without touching the game."
    )
    parser.add_argument("history", type=Path)
    parser.add_argument("--calibration", type=Path, default=Path("data/calibration"))
    parser.add_argument("--window-origin", nargs=2, type=int, default=(50, 10))
    parser.add_argument("--skip-aim", action="store_true")
    args = parser.parse_args()
    levels = json.loads(args.history.read_text(encoding="utf-8"))["levels"]
    print_levels(levels)
    print_execution(levels)

    if not args.skip_aim:
        print_aim(levels, args.calibration, args.window_origin)


if __name__ == "__main__":
    main()
