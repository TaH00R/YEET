import argparse
from math import hypot, sqrt
from statistics import median
from time import perf_counter_ns

from yeet.physics import (
    IntegrationMethod,
    MotionState,
    Projectile,
    constant_gravity,
    integrate,
)
from yeet.world.geometry import Point


def evaluate(projectile, method, duration, steps, iterations):
    initial = MotionState(
        time=0,
        position=projectile.origin,
        velocity=projectile.velocity,
    )

    acceleration = constant_gravity(projectile.gravity)

    states = integrate(
        initial,
        acceleration,
        duration,
        steps,
        method,
    )

    errors = []

    for state in states:
        expected = projectile.position_at(state.time)

        errors.append(
            hypot(
                state.position.x - expected.x,
                state.position.y - expected.y,
            )
        )

    rmse = sqrt(sum(error**2 for error in errors) / len(errors))

    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()

        integrate(
            initial,
            acceleration,
            duration,
            steps,
            method,
        )

        timings.append(perf_counter_ns() - start)

    latency = median(timings)

    return {
        "final_error": errors[-1],
        "maximum_error": max(errors),
        "rmse": rmse,
        "median_us": latency / 1000,
        "steps_per_second": steps * 1e9 / latency,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--duration", type=float, default=4)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        default=[10, 60, 120, 240, 1000],
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    if args.duration <= 0:
        parser.error("Duration must be positive")

    if any(steps < 1 for steps in args.steps):
        parser.error("Step counts must be positive")

    projectile = Projectile(
        Point(0, 0),
        Point(10, 20),
        10,
    )

    print("========== INTEGRATION COMPARISON ==========")
    print(f"Duration: {args.duration}")
    print(f"Iterations: {args.iterations}")

    for method in IntegrationMethod:
        print(f"\nMETHOD: {method.value.upper()}")

        for steps in args.steps:
            result = evaluate(
                projectile,
                method,
                args.duration,
                steps,
                args.iterations,
            )

            print(
                f"Steps: {steps:5d} | "
                f"dt: {args.duration / steps:.6f} | "
                f"Final: {result['final_error']:.9e} | "
                f"Max: {result['maximum_error']:.9e} | "
                f"RMSE: {result['rmse']:.9e} | "
                f"Latency: {result['median_us']:.2f} us | "
                f"Steps/s: {result['steps_per_second']:.0f}"
            )


if __name__ == "__main__":
    main()
