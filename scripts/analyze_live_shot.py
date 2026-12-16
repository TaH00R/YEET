import argparse
import json
from math import atan2, degrees, hypot
from pathlib import Path

import cv2
import numpy as np
from shoot_at import load_models

from yeet.physics import (
    TrajectoryObservation,
    fit_fixed_gravity,
)
from yeet.vision.flight_tracker import (
    TrackingFrame,
    detect_red_birds,
    track_flight,
)
from yeet.world.geometry import Point


def analyze(directory, calibration):
    flight = directory / "flight"

    metadata = json.loads((flight / "metadata.json").read_text())

    launch = metadata["launch"]

    anchor = Point(**launch["anchor"])
    release = Point(**launch["release"])
    pullback = Point(**launch["pullback"])

    release_time = launch["release_time"]

    (
        gravity,
        launch_model,
        position_model,
        _,
        _,
    ) = load_models(calibration)

    predicted_origin = position_model.predict(pullback)
    predicted_velocity = launch_model.predict(pullback)

    frames = []

    print("Detecting bird candidates...", flush=True)

    for record in metadata["frames"]:
        if record["time"] <= release_time:
            continue

        image = cv2.imread(str(flight / record["filename"]))

        if image is None:
            raise RuntimeError(f"Cannot read {record['filename']}")

        frames.append(
            TrackingFrame(
                index=record["index"],
                time=record["time"],
                candidates=detect_red_birds(image),
            )
        )

    tracking = track_flight(
        frames=frames,
        release=release,
        release_time=release_time,
        gravity=gravity,
        tolerance=15,
        min_samples=5,
    )

    observations = tuple(
        TrajectoryObservation(
            time=item.time - release_time,
            position=Point(
                item.position.x - anchor.x,
                anchor.y - item.position.y,
            ),
        )
        for item in tracking.observations
    )

    fitted = fit_fixed_gravity(
        observations,
        gravity,
    )

    reference = fitted.reference_time

    fitted_origin = fitted.projectile.origin
    fitted_velocity = fitted.projectile.velocity

    actual_origin = Point(
        fitted_origin.x - fitted_velocity.x * reference,
        fitted_origin.y - fitted_velocity.y * reference - 0.5 * gravity * reference**2,
    )

    actual_velocity = Point(
        fitted_velocity.x,
        fitted_velocity.y + gravity * reference,
    )

    predicted_speed = hypot(
        predicted_velocity.x,
        predicted_velocity.y,
    )

    actual_speed = hypot(
        actual_velocity.x,
        actual_velocity.y,
    )

    predicted_angle = degrees(
        atan2(
            predicted_velocity.y,
            predicted_velocity.x,
        )
    )

    actual_angle = degrees(
        atan2(
            actual_velocity.y,
            actual_velocity.x,
        )
    )

    errors = []

    preview = cv2.imread(str(directory / "before.png"))

    if preview is None:
        raise RuntimeError("Missing before.png")

    for item in tracking.observations:
        t = item.time - release_time

        predicted = Point(
            anchor.x + predicted_origin.x + predicted_velocity.x * t,
            anchor.y
            - predicted_origin.y
            - predicted_velocity.y * t
            + 0.5 * gravity * t**2,
        )

        error = hypot(
            predicted.x - item.position.x,
            predicted.y - item.position.y,
        )

        errors.append(error)

        cv2.circle(
            preview,
            (
                round(predicted.x),
                round(predicted.y),
            ),
            3,
            (255, 255, 0),
            -1,
        )

        cv2.circle(
            preview,
            (
                round(item.position.x),
                round(item.position.y),
            ),
            4,
            (0, 0, 255),
            -1,
        )

    rmse = float(np.sqrt(np.mean(np.square(errors))))

    speed_error = actual_speed - predicted_speed
    angle_error = actual_angle - predicted_angle

    origin_error = hypot(
        actual_origin.x - predicted_origin.x,
        actual_origin.y - predicted_origin.y,
    )

    report = {
        "observations": len(observations),
        "tracking_coverage": tracking.coverage,
        "tracking_rmse": tracking.rmse,
        "flight_duration": tracking.duration,
        "gravity": gravity,
        "commanded_distance": launch["distance"],
        "commanded_angle": launch["angle"],
        "predicted": {
            "origin": [
                predicted_origin.x,
                predicted_origin.y,
            ],
            "velocity": [
                predicted_velocity.x,
                predicted_velocity.y,
            ],
            "speed": predicted_speed,
            "angle": predicted_angle,
        },
        "actual": {
            "origin": [
                actual_origin.x,
                actual_origin.y,
            ],
            "velocity": [
                actual_velocity.x,
                actual_velocity.y,
            ],
            "speed": actual_speed,
            "angle": actual_angle,
        },
        "errors": {
            "speed": speed_error,
            "angle": angle_error,
            "origin": origin_error,
            "trajectory_rmse": rmse,
            "maximum": max(errors),
        },
    }

    print("\n========== TRACKING ==========")
    print(f"Observations: {len(observations)}")
    print(f"Coverage: {tracking.coverage:.2%}")
    print(f"Duration: {tracking.duration:.4f}s")
    print(f"Fitted RMSE: {tracking.rmse:.4f} px")

    print("\n========== LAUNCH COMPARISON ==========")

    rows = (
        ("Origin X", predicted_origin.x, actual_origin.x),
        ("Origin Y", predicted_origin.y, actual_origin.y),
        ("Velocity X", predicted_velocity.x, actual_velocity.x),
        ("Velocity Y", predicted_velocity.y, actual_velocity.y),
        ("Speed", predicted_speed, actual_speed),
        ("Angle", predicted_angle, actual_angle),
    )

    print(f"{'Parameter':15s} {'Predicted':>12s} {'Actual':>12s} {'Error':>12s}")

    for name, expected, measured in rows:
        print(
            f"{name:15s} {expected:12.4f} {measured:12.4f} {measured - expected:12.4f}"
        )

    print("\n========== TRAJECTORY ERROR ==========")
    print(f"RMSE: {rmse:.4f} px")
    print(f"Maximum error: {max(errors):.4f} px")
    print(f"Origin error: {origin_error:.4f} px")
    print(f"Speed error: {speed_error:+.4f} px/s")
    print(f"Angle error: {angle_error:+.4f} deg")

    cv2.putText(
        preview,
        "CYAN: Predicted | RED: Observed",
        (300, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    output = directory / "trajectory_comparison.png"

    if not cv2.imwrite(str(output), preview):
        raise RuntimeError("Failed to save comparison")

    (directory / "flight_analysis.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nResults: {directory}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "directory",
        type=Path,
    )

    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/calibration"),
    )

    args = parser.parse_args()

    analyze(
        args.directory,
        args.calibration,
    )


if __name__ == "__main__":
    main()
