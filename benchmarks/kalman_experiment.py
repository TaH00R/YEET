from math import sqrt
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.vision.kalman import (
    KalmanConfig,
    KalmanFilter,
)
from yeet.world.geometry import Point


def rmse(errors):
    if not errors:
        return 0.0

    return sqrt(sum(errors) / len(errors))


def experiment(
    noise=5.0,
    process_noise=0.1,
    velocity=None,
    dropout=0.0,
    frames=2000,
    maneuver=False,
):
    if velocity is None:
        velocity = Point(0.0, 0.0)

    if velocity is None:
        velocity = Point(0.0, 0.0)

    rng = Random(42)

    kf = KalmanFilter(
        KalmanConfig(
            measurement_variance=noise**2,
            acceleration_variance=process_noise,
        )
    )

    truth = Point(100.0, 100.0)
    state = kf.initialize(truth)

    raw_errors = []
    filtered_visible_errors = []
    filtered_all_errors = []
    missing_errors = []
    velocity_errors = []
    timings = []

    for frame in range(frames):
        if maneuver and frame == frames // 2:
            velocity = Point(
                -velocity.x,
                -velocity.y,
            )

        truth = Point(
            truth.x + velocity.x,
            truth.y + velocity.y,
        )

        measurement = Point(
            truth.x + rng.gauss(0.0, noise),
            truth.y + rng.gauss(0.0, noise),
        )

        if rng.random() < dropout:
            measurement = None

        start = perf_counter_ns()

        state = kf.step(
            state,
            measurement,
        )

        timings.append((perf_counter_ns() - start) / 1000)

        if frame < 50:
            continue

        error = state.position.distance_to(truth) ** 2

        filtered_all_errors.append(error)

        velocity_errors.append(state.velocity.distance_to(velocity) ** 2)

        if measurement is None:
            missing_errors.append(error)
        else:
            raw_errors.append(measurement.distance_to(truth) ** 2)

            filtered_visible_errors.append(error)

    raw = rmse(raw_errors)
    filtered = rmse(filtered_visible_errors)

    improvement = 100.0 * (1.0 - filtered / raw) if raw > 0 else 0.0

    print(f"Measurement std: {noise:.2f} px")
    print(f"Acceleration variance: {process_noise}")
    print(f"Dropout: {dropout:.0%}")
    print(f"Maneuver: {maneuver}")
    print(f"Raw visible RMSE: {raw:.4f} px")
    print(f"Filtered visible RMSE: {filtered:.4f} px")

    print(f"Filtered overall RMSE: {rmse(filtered_all_errors):.4f} px")

    print(f"Missing observation RMSE: {rmse(missing_errors):.4f} px")

    print(f"Velocity RMSE: {rmse(velocity_errors):.4f} px/frame")

    print(f"Noise reduction: {improvement:.2f}%")
    print(f"Median update: {median(timings):.3f} us")
    print()


def occlusion_experiment():
    rng = Random(42)

    kf = KalmanFilter(
        KalmanConfig(
            measurement_variance=9.0,
            acceleration_variance=0.01,
        )
    )

    truth = Point(100.0, 100.0)
    velocity = Point(5.0, -2.0)

    state = kf.initialize(truth)

    for _ in range(100):
        truth = Point(
            truth.x + velocity.x,
            truth.y + velocity.y,
        )

        measurement = Point(
            truth.x + rng.gauss(0, 3),
            truth.y + rng.gauss(0, 3),
        )

        state = kf.step(state, measurement)

    last_observation = measurement
    predicted = state
    future = truth

    for frame in range(1, 21):
        future = Point(
            future.x + velocity.x,
            future.y + velocity.y,
        )

        predicted = kf.step(
            predicted,
            None,
        )

        static_error = last_observation.distance_to(future)

        prediction_error = predicted.position.distance_to(future)

        print(
            f"Missing: {frame:2d} | "
            f"Static: {static_error:8.3f} px | "
            f"Kalman: {prediction_error:8.3f} px | "
            f"Uncertainty: "
            f"{predicted.position_uncertainty:8.3f} px"
        )


def throughput_experiment():
    kf = KalmanFilter()

    for count in (1, 10, 50, 100, 200, 500, 1000):
        states = [kf.initialize(Point(float(i), 100.0)) for i in range(count)]

        measurements = [Point(float(i) + 2.0, 101.0) for i in range(count)]

        timings = []

        for _ in range(200):
            start = perf_counter_ns()

            states = [
                kf.step(state, measurement)
                for state, measurement in zip(
                    states,
                    measurements,
                    strict=True,
                )
            ]

            timings.append((perf_counter_ns() - start) / 1e6)

        latency = median(timings)

        print(
            f"Entities: {count:4d} | "
            f"Median: {latency:8.4f} ms | "
            f"Updates/s: "
            f"{count * 1000 / latency:,.0f}"
        )


def main():
    print("========== STATIONARY FILTERING ==========")

    for noise in (1.0, 3.0, 5.0, 10.0, 20.0, 30.0):
        experiment(noise=noise)

    print("========== MOVING OBJECTS ==========")

    for speed in (1.0, 5.0, 10.0, 20.0):
        experiment(
            noise=5.0,
            velocity=Point(speed, -speed / 2.0),
        )

    print("========== DETECTION DROPOUT ==========")

    for dropout in (0.0, 0.1, 0.3, 0.5, 0.7):
        experiment(
            noise=5.0,
            velocity=Point(5.0, -2.0),
            dropout=dropout,
        )

    print("========== PROCESS NOISE ==========")

    for q in (
        0.001,
        0.01,
        0.1,
        1.0,
        10.0,
        100.0,
    ):
        experiment(
            noise=5.0,
            velocity=Point(10.0, -5.0),
            process_noise=q,
            maneuver=True,
        )

    print("========== OCCLUSION PREDICTION ==========")

    occlusion_experiment()

    print("========== KALMAN THROUGHPUT ==========")

    throughput_experiment()


if __name__ == "__main__":
    main()
