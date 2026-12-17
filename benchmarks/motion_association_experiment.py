from math import sqrt
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.vision.association import associate_entities
from yeet.vision.kalman import (
    KalmanConfig,
    KalmanFilter,
)
from yeet.vision.motion_association import (
    MotionAssociationConfig,
    MotionCandidate,
    associate_motion,
)
from yeet.world.entities import EntityObservation
from yeet.world.geometry import BoundingBox, Point


def observation(entity_id, x, y):
    bbox = BoundingBox(
        round(x),
        round(y),
        30,
        30,
    )

    return EntityObservation(
        id=entity_id,
        center=bbox.center,
        bbox=bbox,
        score=0.95,
    )


def count_correct(result, tracks, detections):
    return sum(
        tracks[match.track_index].id == detections[match.detection_index].id
        for match in result.matches
    )


def experiment(
    count=50,
    frames=300,
    jitter=5,
    speed=0.0,
    dropout=0.1,
    process_noise=0.1,
    gate_probability=0.99,
):
    rng = Random(42)

    variance = max(
        1.0,
        jitter * (jitter + 1) / 3.0,
    )

    kf = KalmanFilter(
        KalmanConfig(
            measurement_variance=variance,
            acceleration_variance=process_noise,
            initial_position_variance=variance,
        )
    )

    config = MotionAssociationConfig(
        measurement_variance=variance,
        gate_probability=gate_probability,
    )

    positions = []
    velocities = []
    previous = []
    states = []

    for i in range(count):
        x = 100 + (i % 10) * 48
        y = 100 + (i // 10) * 48

        positions.append([float(x), float(y)])

        velocities.append(Point(speed, -speed / 2.0))

        detection = observation(i + 1, x, y)

        previous.append(detection)

        states.append(kf.initialize(detection.center))

    expected = 0
    baseline_correct = 0
    motion_correct = 0
    baseline_matched = 0
    motion_matched = 0

    baseline_timings = []
    motion_timings = []

    prediction_errors = []
    previous_errors = []

    for frame in range(frames):
        detections = []
        by_id = {}

        for i, position in enumerate(positions):
            velocity = velocities[i]

            position[0] += velocity.x
            position[1] += velocity.y

            if frame >= 20 and rng.random() < dropout:
                continue

            detection = observation(
                i + 1,
                position[0] + rng.randint(-jitter, jitter),
                position[1] + rng.randint(-jitter, jitter),
            )

            detections.append(detection)
            by_id[i + 1] = detection

        rng.shuffle(detections)

        predicted = [kf.predict(state) for state in states]

        candidates = [
            MotionCandidate(obs, state)
            for obs, state in zip(
                previous,
                predicted,
                strict=True,
            )
        ]

        start = perf_counter_ns()

        baseline = associate_entities(
            previous,
            detections,
        )

        baseline_elapsed = (perf_counter_ns() - start) / 1e6

        start = perf_counter_ns()

        motion = associate_motion(
            candidates,
            detections,
            config,
        )

        motion_elapsed = (perf_counter_ns() - start) / 1e6

        if frame >= 20:
            expected += len(detections)

            baseline_matched += len(baseline.matches)

            motion_matched += len(motion.matches)

            baseline_correct += count_correct(
                baseline,
                previous,
                detections,
            )

            motion_correct += count_correct(
                motion,
                previous,
                detections,
            )

            baseline_timings.append(baseline_elapsed)

            motion_timings.append(motion_elapsed)

            for i, (x, y) in enumerate(positions):
                truth = Point(x + 15, y + 15)

                prediction_errors.append(predicted[i].position.distance_to(truth) ** 2)

                previous_errors.append(previous[i].center.distance_to(truth) ** 2)

        for i in range(count):
            detection = by_id.get(i + 1)

            if detection is None:
                states[i] = predicted[i]
                continue

            states[i] = kf.correct(
                predicted[i],
                detection.center,
            ).state

            previous[i] = detection

    def report(label, correct, matched, timings):
        print(f"{label}:")
        print(f"  Identity accuracy: {correct / max(1, expected):.2%}")
        print(f"  Match precision: {correct / max(1, matched):.2%}")
        print(f"  Match rate: {matched / max(1, expected):.2%}")
        print(f"  Median association: {median(timings):.4f} ms")

    print(f"Entities: {count}")
    print(f"Jitter: +/- {jitter} px")
    print(f"Speed X: {speed} px/frame")
    print(f"Dropout: {dropout:.0%}")
    print(f"Process variance: {process_noise}")
    print(f"Gate probability: {gate_probability:.1%}")

    report(
        "GEOMETRIC",
        baseline_correct,
        baseline_matched,
        baseline_timings,
    )

    report(
        "MOTION-AWARE",
        motion_correct,
        motion_matched,
        motion_timings,
    )

    previous_rmse = sqrt(sum(previous_errors) / len(previous_errors))

    prediction_rmse = sqrt(sum(prediction_errors) / len(prediction_errors))

    print(f"Previous position RMSE: {previous_rmse:.4f} px")

    print(f"Predicted position RMSE: {prediction_rmse:.4f} px")

    print()


def main():
    print("========== NOISE ROBUSTNESS ==========")

    for jitter in (0, 5, 10, 15, 20, 25, 30):
        experiment(jitter=jitter)

    print("========== MOVING ENTITIES ==========")

    for speed in (0, 5, 10, 20, 30, 40):
        experiment(
            jitter=5,
            speed=speed,
        )

    print("========== DETECTION DROPOUT ==========")

    for dropout in (0.0, 0.1, 0.3, 0.5, 0.7):
        experiment(
            jitter=10,
            speed=10,
            dropout=dropout,
        )

    print("========== STATISTICAL GATING ==========")

    for probability in (
        0.90,
        0.95,
        0.975,
        0.99,
        0.999,
    ):
        experiment(
            jitter=15,
            speed=10,
            gate_probability=probability,
        )

    print("========== ASSOCIATION SCALING ==========")

    for count in (5, 10, 25, 50, 100, 200):
        experiment(
            count=count,
            frames=150,
        )


if __name__ == "__main__":
    main()
