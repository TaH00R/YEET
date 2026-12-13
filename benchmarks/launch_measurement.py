import argparse
import json
from math import atan2, degrees, hypot
from pathlib import Path

from yeet.physics import (
    TrajectoryObservation,
    fit_fixed_gravity,
)
from yeet.world.geometry import Point


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "directory",
        type=Path,
    )

    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/calibration/physics.json"),
    )

    args = parser.parse_args()

    metadata = json.loads((args.directory / "metadata.json").read_text())

    annotations = json.loads((args.directory / "annotations.json").read_text())

    calibration = json.loads(args.calibration.read_text())

    if annotations["coordinate_system"] != "screen":
        raise ValueError("Expected screen coordinates")

    gravity = calibration["gravity"]
    launch = metadata["launch"]
    release_time = launch["release_time"]

    entries = sorted(
        annotations["observations"],
        key=lambda item: item["time"],
    )

    valid = [item for item in entries if item["time"] > release_time]

    removed = len(entries) - len(valid)

    if len(valid) < 5:
        raise ValueError("Insufficient airborne observations")

    anchor = launch["anchor"]

    observations = tuple(
        TrajectoryObservation(
            time=item["time"],
            position=Point(
                item["x"] - anchor["x"],
                anchor["y"] - item["y"],
            ),
        )
        for item in valid
    )

    result = fit_fixed_gravity(
        observations,
        gravity,
    )

    dt = result.reference_time - release_time

    origin = result.projectile.origin
    velocity = result.projectile.velocity

    launch_velocity = Point(
        velocity.x,
        velocity.y + gravity * dt,
    )

    launch_position = Point(
        origin.x - velocity.x * dt,
        origin.y - velocity.y * dt - 0.5 * gravity * dt**2,
    )

    speed = hypot(
        launch_velocity.x,
        launch_velocity.y,
    )

    angle = degrees(
        atan2(
            launch_velocity.y,
            launch_velocity.x,
        )
    )

    pullback = launch["pullback"]

    commanded_distance = hypot(
        pullback["x"],
        pullback["y"],
    )

    gain = speed / commanded_distance

    position_error = hypot(
        launch_position.x + pullback["x"],
        launch_position.y + pullback["y"],
    )

    measurement = {
        "schema_version": 1,
        "gravity": gravity,
        "observations": len(observations),
        "removed_prelaunch": removed,
        "duration": result.duration,
        "pullback": pullback,
        "commanded_angle": launch["angle"],
        "commanded_distance": commanded_distance,
        "release_time": release_time,
        "observation_delay": dt,
        "launch_position": {
            "x": launch_position.x,
            "y": launch_position.y,
        },
        "launch_velocity": {
            "x": launch_velocity.x,
            "y": launch_velocity.y,
        },
        "launch_speed": speed,
        "launch_angle": angle,
        "speed_gain": gain,
        "angle_error": angle - launch["angle"],
        "release_position_error": position_error,
        "rmse": result.rmse,
        "maximum_error": result.maximum_error,
        "r_squared": result.r_squared,
    }

    output = args.directory / "measurement.json"

    output.write_text(
        json.dumps(measurement, indent=2),
        encoding="utf-8",
    )

    print("========== LAUNCH MEASUREMENT ==========")
    print(f"Gravity: {gravity:.6f} px/s²")
    print(f"Observations: {len(observations)}")
    print(f"Prelaunch removed: {removed}")
    print(f"Observed duration: {result.duration:.6f}s")
    print(f"Observation delay: {dt * 1000:.3f}ms")

    print("\n========== LAUNCH INPUT ==========")
    print(f"Pullback X: {pullback['x']:.6f} px")
    print(f"Pullback Y: {pullback['y']:.6f} px")
    print(f"Distance: {commanded_distance:.6f} px")
    print(f"Commanded angle: {launch['angle']:.6f}")

    print("\n========== LEARNED OUTPUT ==========")
    print(f"Launch position: {launch_position}")
    print(f"Launch velocity: {launch_velocity}")
    print(f"Launch speed: {speed:.6f} px/s")
    print(f"Launch angle: {angle:.6f}")
    print(f"Speed gain: {gain:.6f} s^-1")
    print(f"Angle error: {angle - launch['angle']:.6f}")
    print(f"Release position error: {position_error:.6f} px")

    print("\n========== FIT QUALITY ==========")
    print(f"RMSE: {result.rmse:.6f} px")
    print(f"Maximum error: {result.maximum_error:.6f} px")
    print(f"R2: {result.r_squared:.9f}")
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
