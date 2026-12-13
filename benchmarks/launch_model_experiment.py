import argparse
import json
from dataclasses import asdict
from math import atan2, degrees, fsum, hypot, sqrt
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from yeet.physics.launch_model import (
    LaunchModelKind,
    LaunchSample,
    fit_launch_model,
)
from yeet.world.geometry import Point


def load_samples(path):
    data = json.loads(path.read_text())

    names = []
    samples = []

    for item in data["samples"]:
        names.append(item["id"])

        samples.append(
            LaunchSample(
                pullback=Point(
                    item["pullback"]["x"],
                    item["pullback"]["y"],
                ),
                velocity=Point(
                    item["launch_velocity"]["x"],
                    item["launch_velocity"]["y"],
                ),
            )
        )

    return names, tuple(samples)


def angle_error(predicted, actual):
    first = degrees(atan2(predicted.y, predicted.x))

    second = degrees(atan2(actual.y, actual.x))

    return abs((first - second + 180) % 360 - 180)


def cross_validate(samples, kind, grid_size):
    errors = []
    angular = []
    speed_errors = []

    for index, sample in enumerate(samples):
        train = tuple(
            candidate for other, candidate in enumerate(samples) if other != index
        )

        result = fit_launch_model(
            train,
            kind,
            grid_size,
        )

        predicted = result.model.predict(sample.pullback)

        error = hypot(
            predicted.x - sample.velocity.x,
            predicted.y - sample.velocity.y,
        )

        errors.append(error)

        angular.append(
            angle_error(
                predicted,
                sample.velocity,
            )
        )

        speed_errors.append(abs(hypot(*predicted.as_tuple()) - sample.speed))

    return {
        "rmse": sqrt(fsum(error**2 for error in errors) / len(errors)),
        "median_error": median(errors),
        "maximum_error": max(errors),
        "median_angle_error": median(angular),
        "median_speed_error": median(speed_errors),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/calibration/launch_dataset.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/calibration/launch_model.json"),
    )

    parser.add_argument(
        "--grid-size",
        type=int,
        default=600,
    )

    args = parser.parse_args()

    names, samples = load_samples(args.dataset)

    if len(samples) < 6:
        parser.error("Insufficient launch samples")

    print("========== LAUNCH MODEL TRAINING ==========")
    print(f"Samples: {len(samples)}")
    print(f"Grid size: {args.grid_size}")

    results = []

    for kind in LaunchModelKind:
        start = perf_counter_ns()

        fit = fit_launch_model(
            samples,
            kind,
            args.grid_size,
        )

        elapsed = (perf_counter_ns() - start) / 1e6

        validation = cross_validate(
            samples,
            kind,
            args.grid_size,
        )

        model = fit.model

        results.append((fit, validation))

        print(f"\n========== {kind.upper()} ==========")
        print(f"Gain X: {model.gain_x:.6f}")
        print(f"Gain Y: {model.gain_y:.6f}")
        print(f"Maximum speed: {model.maximum_speed}")
        print(f"Saturation distance: {model.saturation_distance}")
        print(f"Rotation: {degrees(model.rotation):.6f} deg")
        print(f"Training RMSE: {fit.rmse:.6f} px/s")
        print(f"Validation RMSE: {validation['rmse']:.6f} px/s")
        print(f"Median validation error: {validation['median_error']:.6f} px/s")
        print(f"Maximum validation error: {validation['maximum_error']:.6f} px/s")
        print(f"Median angle error: {validation['median_angle_error']:.6f} deg")
        print(f"Median speed error: {validation['median_speed_error']:.6f} px/s")
        print(f"Training time: {elapsed:.6f} ms")

    best, validation = min(
        results,
        key=lambda item: item[1]["rmse"],
    )

    model = best.model

    print("\n========== SELECTED MODEL ==========")
    print(f"Kind: {model.kind}")
    print(f"Training RMSE: {best.rmse:.6f}")
    print(f"Validation RMSE: {validation['rmse']:.6f}")

    print("\n========== INDIVIDUAL FITS ==========")

    for name, sample in zip(
        names,
        samples,
        strict=True,
    ):
        predicted = model.predict(sample.pullback)

        error = hypot(
            predicted.x - sample.velocity.x,
            predicted.y - sample.velocity.y,
        )

        print(
            f"{name} | "
            f"Actual: {sample.speed:8.3f} | "
            f"Predicted: "
            f"{hypot(*predicted.as_tuple()):8.3f} | "
            f"Velocity error: {error:7.3f}"
        )

    payload = {
        "schema_version": 1,
        "model": asdict(model),
        "samples": len(samples),
        "training_rmse": best.rmse,
        "validation": validation,
        "training_domain": {
            "minimum_distance": min(sample.distance for sample in samples),
            "maximum_distance": max(sample.distance for sample in samples),
            "minimum_angle": min(
                degrees(
                    atan2(
                        sample.pullback.y,
                        sample.pullback.x,
                    )
                )
                for sample in samples
            ),
            "maximum_angle": max(
                degrees(
                    atan2(
                        sample.pullback.y,
                        sample.pullback.x,
                    )
                )
                for sample in samples
            ),
        },
        "comparison": {
            str(fit.model.kind): {
                "training_rmse": fit.rmse,
                "validation": metrics,
            }
            for fit, metrics in results
        },
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
