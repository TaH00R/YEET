import argparse
import json
from math import fsum, sqrt
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from yeet.physics import (
    TrajectoryObservation,
    fit_fixed_gravity,
    fit_projectile,
    fit_shared_gravity,
)
from yeet.world.geometry import Point


def load_flight(path):
    data = json.loads(path.read_text())

    if data["coordinate_system"] != "screen":
        raise ValueError("Expected screen coordinates")

    entries = sorted(
        data["observations"],
        key=lambda item: item["time"],
    )

    if len(entries) < 5:
        raise ValueError("Insufficient observations")

    first = entries[0]

    return tuple(
        TrajectoryObservation(
            time=item["time"] - first["time"],
            position=Point(
                item["x"] - first["x"],
                first["y"] - item["y"],
            ),
        )
        for item in entries
    )


def split_flight(observations, fraction):
    split = int(len(observations) * fraction)
    split = max(3, min(split, len(observations) - 2))

    return observations[:split], observations[split:]


def prediction_rmse(result, observations):
    errors = []

    for observation in observations:
        predicted = result.position_at(observation.time)

        errors.append(predicted.distance_to(observation.position))

    return sqrt(fsum(error**2 for error in errors) / len(errors))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/flights"),
    )

    parser.add_argument(
        "--shots",
        nargs="+",
    )

    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.7,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--output",
        type=Path,
    )

    args = parser.parse_args()

    if not 0 < args.train_fraction < 1:
        parser.error("Invalid training fraction")

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    paths = sorted(args.root.glob("*/annotations.json"))

    if args.shots:
        paths = [path for path in paths if path.parent.name in args.shots]

    names = []
    flights = []

    for path in paths:
        try:
            observations = load_flight(path)
        except (ValueError, KeyError, OSError) as error:
            print(f"SKIPPED {path.parent.name}: {error}")
            continue

        names.append(path.parent.name)
        flights.append(observations)

    if len(flights) < 2:
        parser.error("At least two valid flights are required")

    shared = fit_shared_gravity(flights)

    print("========== SHARED GRAVITY ==========")
    print(f"Flights:       {len(flights)}")
    print(f"Observations:  {shared.observations}")
    print(f"Gravity:       {shared.gravity:.6f} px/s²")
    print(f"Combined RMSE: {shared.rmse:.6f} px")
    print(f"Maximum error: {shared.maximum_error:.6f} px")

    print("\n========== INDIVIDUAL FLIGHTS ==========")

    for name, flight, result, weight in zip(
        names,
        flights,
        shared.flights,
        shared.weights,
        strict=True,
    ):
        try:
            independent = fit_projectile(flight)
            independent_gravity = f"{independent.gravity:.6f}"
            independent_rmse = f"{independent.rmse:.6f}"
        except ValueError:
            independent_gravity = "INVALID"
            independent_rmse = "INVALID"

        print(
            f"{name} | "
            f"Samples: {len(flight):3d} | "
            f"Duration: {result.duration:.4f}s | "
            f"Individual g: {independent_gravity} | "
            f"Weight: {weight * 100:6.2f}% | "
            f"Independent RMSE: {independent_rmse} | "
            f"Shared RMSE: {result.rmse:.6f}"
        )

    print("\n========== LEAVE-ONE-FLIGHT-OUT ==========")

    fixed_errors = []
    independent_errors = []

    for index, (name, flight) in enumerate(zip(names, flights, strict=True)):
        others = [candidate for i, candidate in enumerate(flights) if i != index]

        gravity = fit_shared_gravity(others).gravity

        train, test = split_flight(
            flight,
            args.train_fraction,
        )

        fixed = fit_fixed_gravity(train, gravity)
        fixed_rmse = prediction_rmse(fixed, test)

        fixed_errors.append(fixed_rmse)

        try:
            independent = fit_projectile(train)
            independent_rmse = prediction_rmse(
                independent,
                test,
            )

            independent_errors.append(independent_rmse)
            independent_text = f"{independent_rmse:.6f}"
        except ValueError:
            independent_text = "INVALID"

        print(
            f"{name} | "
            f"External g: {gravity:.6f} | "
            f"Train: {len(train):2d} | "
            f"Test: {len(test):2d} | "
            f"Independent RMSE: {independent_text} | "
            f"Fixed-gravity RMSE: {fixed_rmse:.6f}"
        )

    print("\n========== VALIDATION SUMMARY ==========")

    if independent_errors:
        print(f"Independent median RMSE: {median(independent_errors):.6f} px")

    print(f"Fixed-gravity median RMSE: {median(fixed_errors):.6f} px")

    print(f"Independent successful fits: {len(independent_errors)}/{len(flights)}")

    print(f"Fixed-gravity successful fits: {len(fixed_errors)}/{len(flights)}")

    timings = []

    for _ in range(args.iterations):
        start = perf_counter_ns()
        fit_shared_gravity(flights)
        timings.append(perf_counter_ns() - start)

    print("\n========== PERFORMANCE ==========")
    print(f"Iterations: {args.iterations}")
    print(f"Median:     {median(timings) / 1000:.3f} us")

    if args.output:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "gravity": shared.gravity,
                    "units": "px/s²",
                    "shots": names,
                    "observations": shared.observations,
                    "rmse": shared.rmse,
                    "maximum_error": shared.maximum_error,
                    "weights": dict(
                        zip(
                            names,
                            shared.weights,
                            strict=True,
                        )
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        print(f"\nSaved calibration: {args.output}")


if __name__ == "__main__":
    main()
