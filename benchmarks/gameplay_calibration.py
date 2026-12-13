import argparse
import json
from itertools import pairwise
from math import fsum, sqrt
from pathlib import Path

import cv2

from yeet.physics import (
    TrajectoryObservation,
    fit_projectile,
)
from yeet.world.geometry import Point, SlingshotCoordinates


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "directory",
        type=Path,
    )

    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.7,
    )

    args = parser.parse_args()

    if not 0 < args.train_fraction < 1:
        parser.error("Training fraction must be between 0 and 1")

    metadata = json.loads((args.directory / "metadata.json").read_text())

    annotations = json.loads((args.directory / "annotations.json").read_text())

    entries = sorted(
        annotations["observations"],
        key=lambda item: item["time"],
    )

    if len(entries) < 5:
        raise ValueError("At least five annotations are required")

    first = entries[0]

    coordinates = SlingshotCoordinates(Point(first["x"], first["y"]))

    observations = [
        TrajectoryObservation(
            item["time"],
            coordinates.to_relative(Point(item["x"], item["y"])),
        )
        for item in entries
    ]

    split = int(len(observations) * args.train_fraction)
    split = max(3, min(split, len(observations) - 2))

    train = observations[:split]
    test = observations[split:]

    result = fit_projectile(train)

    errors = [
        result.position_at(observation.time).distance_to(observation.position)
        for observation in test
    ]

    test_rmse = sqrt(fsum(error**2 for error in errors) / len(errors))

    print("========== GAMEPLAY CALIBRATION ==========")
    print(f"Observations:       {len(observations)}")
    print(f"Training samples:   {len(train)}")
    print(f"Testing samples:    {len(test)}")
    print(f"Training duration:  {result.duration:.6f} s")
    print(f"Effective gravity:  {result.gravity:.6f} px/s²")
    print(f"Initial velocity:   {result.projectile.velocity}")
    print(f"Initial speed:      {result.launch_speed:.6f} px/s")
    print(f"Training RMSE:      {result.rmse:.6f} px")
    print(f"Training R2:        {result.r_squared:.9f}")
    print(f"Testing RMSE:       {test_rmse:.6f} px")
    print(f"Maximum test error: {max(errors):.6f} px")

    full_result = fit_projectile(observations)

    print("\n========== FULL-DATA ESTIMATE ==========")
    print(f"Gravity:  {full_result.gravity:.6f} px/s²")
    print(f"Velocity: {full_result.projectile.velocity}")
    print(f"RMSE:     {full_result.rmse:.6f} px")

    image = cv2.imread(
        str(args.directory / metadata["frames"][first["index"]]["filename"])
    )

    if image is None:
        raise RuntimeError("Failed to load reference frame")

    start = observations[0].time
    end = observations[-1].time

    predicted = []

    for index in range(201):
        time = start + (end - start) * index / 200

        point = coordinates.to_screen(result.position_at(time))

        predicted.append((round(point.x), round(point.y)))

        for previous, current in pairwise(predicted):
            cv2.line(
                image,
                previous,
                current,
                (255, 200, 0),
                2,
            )

    for index, item in enumerate(entries):
        color = (0, 255, 0) if index < split else (0, 100, 255)

        cv2.circle(
            image,
            (item["x"], item["y"]),
            4,
            color,
            -1,
        )

    output = args.directory / "calibration_overlay.png"

    if not cv2.imwrite(str(output), image):
        raise RuntimeError("Failed to save calibration overlay")

    print(f"\nOverlay: {output}")


if __name__ == "__main__":
    main()
