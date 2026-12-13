import argparse
import json
import subprocess
import sys
from math import fsum, sqrt
from pathlib import Path
from time import perf_counter_ns

import cv2

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import (
    PositionSample,
    ShotDomain,
    fit_position_model,
    plan_shot,
)
from yeet.world.geometry import Point


def load_models(directory):
    physics = json.loads((directory / "physics.json").read_text())

    launch = json.loads((directory / "launch_model.json").read_text())

    dataset = json.loads((directory / "launch_dataset.json").read_text())

    parameters = launch["model"]

    model = LaunchModel(
        kind=LaunchModelKind(parameters["kind"]),
        gain_x=parameters["gain_x"],
        gain_y=parameters["gain_y"],
        maximum_speed=parameters["maximum_speed"],
        rotation=parameters["rotation"],
    )

    samples = [
        PositionSample(
            pullback=Point(**item["pullback"]),
            position=Point(**item["launch_position"]),
        )
        for item in dataset["samples"]
    ]

    saturation = model.saturation_distance

    if saturation is None:
        raise ValueError("A calibrated saturation model is required")

    position_model = fit_position_model(
        samples,
        saturation,
    )

    errors = [
        position_model.predict(sample.pullback).distance_to(sample.position)
        for sample in samples
    ]

    position_rmse = sqrt(fsum(error**2 for error in errors) / len(errors))

    bounds = launch["training_domain"]

    domain = ShotDomain(
        minimum_distance=bounds["minimum_distance"],
        maximum_distance=bounds["maximum_distance"],
        minimum_angle=bounds["minimum_angle"],
        maximum_angle=bounds["maximum_angle"],
    )

    return (
        physics["gravity"],
        model,
        position_model,
        position_rmse,
        domain,
    )


def to_screen(anchor, position):
    return (
        round(anchor.x + position.x),
        round(anchor.y - position.y),
    )


def save_preview(
    anchor,
    target,
    plan,
    output,
):
    window = focus_game_window()
    image = capture_frame(window).copy()

    previous = None

    for index in range(201):
        time = plan.flight_time * index / 200

        position = plan.projectile.position_at(time)

        current = to_screen(
            anchor,
            position,
        )

        if previous is not None:
            cv2.line(
                image,
                previous,
                current,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

        previous = current

    release = (
        round(anchor.x - plan.pullback.x),
        round(anchor.y + plan.pullback.y),
    )

    origin = to_screen(
        anchor,
        plan.projectile.origin,
    )

    cv2.circle(
        image,
        anchor.as_tuple()
        if isinstance(anchor.x, int) and isinstance(anchor.y, int)
        else (round(anchor.x), round(anchor.y)),
        7,
        (255, 255, 255),
        2,
    )

    cv2.circle(
        image,
        release,
        7,
        (255, 0, 255),
        2,
    )

    cv2.circle(
        image,
        origin,
        7,
        (0, 165, 255),
        2,
    )

    cv2.circle(
        image,
        (round(target.x), round(target.y)),
        12,
        (0, 255, 0),
        2,
    )

    cv2.circle(
        image,
        to_screen(anchor, plan.impact),
        4,
        (0, 0, 255),
        -1,
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(str(output), image):
        raise RuntimeError("Failed to save preview")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--anchor",
        nargs=2,
        type=float,
        required=True,
    )

    parser.add_argument(
        "--target",
        nargs=2,
        type=float,
        required=True,
    )

    parser.add_argument(
        "--scale",
        nargs=2,
        type=float,
        default=[2, 2],
    )

    parser.add_argument(
        "--offset",
        nargs=2,
        type=float,
        default=[0, 0],
    )

    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/calibration"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/targeted/shot_001"),
    )

    parser.add_argument(
        "--preview",
        type=Path,
        default=Path("data/targeted/preview.png"),
    )

    parser.add_argument(
        "--max-miss",
        type=float,
        default=5,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    anchor = Point(*args.anchor)
    target = Point(*args.target)

    relative_target = Point(
        target.x - anchor.x,
        anchor.y - target.y,
    )

    (
        gravity,
        launch_model,
        position_model,
        position_rmse,
        domain,
    ) = load_models(args.calibration)

    start = perf_counter_ns()

    plan = plan_shot(
        relative_target,
        launch_model,
        position_model,
        gravity,
        domain,
    )

    elapsed = (perf_counter_ns() - start) / 1e6

    print("========== TARGETED SHOT ==========")
    print(f"Anchor: {anchor}")
    print(f"Target: {target}")
    print(f"Relative target: {relative_target}")
    print(f"Gravity: {gravity:.6f}")
    print(f"Position model RMSE: {position_rmse:.6f}px")

    print("\n========== OPTIMAL CONTROL ==========")
    print(f"Distance: {plan.distance:.6f}px")
    print(f"Angle: {plan.angle:.6f}deg")
    print(f"Pullback: {plan.pullback}")
    print(f"Predicted origin: {plan.projectile.origin}")
    print(f"Predicted velocity: {plan.projectile.velocity}")
    print(f"Flight time: {plan.flight_time:.6f}s")
    print(f"Predicted miss: {plan.miss_distance:.6f}px")
    print(f"Planning time: {elapsed:.6f}ms")

    save_preview(
        anchor,
        target,
        plan,
        args.preview,
    )

    print(f"\nPreview: {args.preview}")

    if plan.miss_distance > args.max_miss:
        print("REJECTED: Predicted miss exceeds tolerance")
        return

    if not args.execute:
        print("PREVIEW ONLY: No bird launched")
        return

    subprocess.run(
        [
            sys.executable,
            "scripts/record_launch.py",
            "--output",
            str(args.output),
            "--anchor",
            *map(str, args.anchor),
            "--distance",
            str(plan.distance),
            "--angle",
            str(plan.angle),
            "--scale",
            *map(str, args.scale),
            "--offset",
            *map(str, args.offset),
            "--duration",
            str(max(6, plan.flight_time + 3)),
            "--execute",
        ],
        check=True,
    )

    payload = {
        "schema_version": 1,
        "target": {
            "x": target.x,
            "y": target.y,
        },
        "distance": plan.distance,
        "angle": plan.angle,
        "predicted_flight_time": plan.flight_time,
        "predicted_miss": plan.miss_distance,
        "planning_time_ms": elapsed,
    }

    (args.output / "plan.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
