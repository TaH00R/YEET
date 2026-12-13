import argparse
from math import fsum, hypot, sqrt
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.physics import (
    Projectile,
    TrajectoryObservation,
    fit_projectile,
)
from yeet.world.geometry import Point


def generate_observations(
    projectile,
    count,
    duration,
    noise,
    seed,
):
    rng = Random(seed)

    observations = []

    for index in range(count):
        time = duration * index / (count - 1)
        position = projectile.position_at(time)

        observations.append(
            TrajectoryObservation(
                time,
                Point(
                    position.x + rng.gauss(0, noise),
                    position.y + rng.gauss(0, noise),
                ),
            )
        )

    return observations


def prediction_error(
    result,
    projectile,
    duration,
):
    errors = []

    for index in range(1, 101):
        time = duration * (1 + index / 100)

        expected = projectile.position_at(time)
        predicted = result.position_at(time)

        errors.append(
            hypot(
                predicted.x - expected.x,
                predicted.y - expected.y,
            )
        )

    return sqrt(fsum(error**2 for error in errors) / len(errors))


def evaluate(
    projectile,
    count,
    duration,
    noise,
    trials,
    iterations,
    seed,
):
    gravity_errors = []
    velocity_errors = []
    training_errors = []
    prediction_errors = []
    r_squared_values = []
    rejected = 0
    valid_observations = None

    for index in range(trials):
        observations = generate_observations(
            projectile,
            count,
            duration,
            noise,
            seed + index,
        )

        try:
            result = fit_projectile(observations)
        except ValueError:
            rejected += 1
            continue

        valid_observations = observations

        gravity_errors.append(abs(result.gravity - projectile.gravity))

        velocity_errors.append(
            hypot(
                result.projectile.velocity.x - projectile.velocity.x,
                result.projectile.velocity.y - projectile.velocity.y,
            )
        )

        training_errors.append(result.rmse)

        prediction_errors.append(
            prediction_error(
                result,
                projectile,
                duration,
            )
        )

        r_squared_values.append(result.r_squared)

    if valid_observations is None:
        print(f"All {trials} calibration trials rejected")
        return

    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()
        fit_projectile(valid_observations)
        timings.append(perf_counter_ns() - start)

    print(
        f"Samples: {count:4d} | "
        f"Noise: {noise:5.2f} | "
        f"Gravity error: {median(gravity_errors):.6f} | "
        f"Velocity error: {median(velocity_errors):.6f} | "
        f"Train RMSE: {median(training_errors):.6f} | "
        f"Future RMSE: {median(prediction_errors):.6f} | "
        f"R2: {median(r_squared_values):.6f} | "
        f"Rejected: {rejected:3d}/{trials} | "
        f"Latency: {median(timings) / 1000:.2f} us"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        nargs="+",
        type=int,
        default=[3, 5, 10, 30, 60, 120, 500],
    )

    parser.add_argument(
        "--noise",
        nargs="+",
        type=float,
        default=[0, 0.1, 0.5, 1, 3],
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=3,
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if min(args.samples) < 3:
        parser.error("At least three samples are required")

    if min(args.noise) < 0:
        parser.error("Noise must be nonnegative")

    if args.duration <= 0:
        parser.error("Duration must be positive")

    if args.trials < 1 or args.iterations < 1:
        parser.error("Counts must be positive")

    projectile = Projectile(
        Point(10, 20),
        Point(30, 40),
        9.81,
    )

    print("========== CALIBRATION EXPERIMENT ==========")
    print(f"True origin:   {projectile.origin}")
    print(f"True velocity: {projectile.velocity}")
    print(f"True gravity:  {projectile.gravity}")
    print(f"Duration:      {args.duration}")
    print(f"Trials:        {args.trials}")
    print(f"Iterations:    {args.iterations}")

    for noise in args.noise:
        print(f"\n========== NOISE: {noise} ==========")

        for count in args.samples:
            evaluate(
                projectile,
                count,
                args.duration,
                noise,
                args.trials,
                args.iterations,
                args.seed,
            )


if __name__ == "__main__":
    main()
