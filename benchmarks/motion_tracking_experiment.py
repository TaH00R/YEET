import argparse
from dataclasses import dataclass, field
from math import sqrt
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.vision.kalman import KalmanConfig
from yeet.vision.motion_association import (
    MotionAssociationConfig,
)
from yeet.vision.motion_tracking import (
    MotionEntityTracker,
    MotionTrackingConfig,
)
from yeet.vision.tracking import (
    EntityTracker,
    TrackingConfig,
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


def rmse(errors):
    if not errors:
        return float("nan")

    return sqrt(sum(errors) / len(errors))


@dataclass(slots=True)
class Metrics:
    identities: dict[int, int] = field(default_factory=dict)

    timings: list[float] = field(default_factory=list)

    visible_errors: list[float] = field(default_factory=list)

    missing_errors: list[float] = field(default_factory=list)

    switches: int = 0
    fragmentation: int = 0
    duplicates: int = 0
    covered: int = 0
    expected: int = 0
    visible_count: int = 0
    expected_visible: int = 0
    created: int = 0
    recovered: int = 0
    lost: int = 0

    @property
    def coverage(self):
        return self.covered / max(
            1,
            self.expected,
        )

    @property
    def visible_rmse(self):
        return rmse(self.visible_errors)

    @property
    def missing_rmse(self):
        return rmse(self.missing_errors)

    @property
    def median_latency(self):
        return median(self.timings) if self.timings else float("nan")

    def update(
        self,
        result,
        truth,
        detection_ids,
        elapsed,
        motion=False,
        evaluate=True,
    ):
        if evaluate:
            self.timings.append(elapsed)

            self.expected += len(truth)
            self.expected_visible += len(detection_ids)

            self.created += len(result.created)
            self.recovered += len(result.recovered)
            self.lost += len(result.lost)

        represented = set()

        for item in result.tracks:
            track = item.track if motion else item

            position = item.position if motion else track.observation.center

            entity_id = track.observation.id

            if entity_id not in truth:
                continue

            if track.visible:
                previous = self.identities.get(entity_id)

                if evaluate and previous is not None and previous != track.id:
                    self.switches += 1

                    if track.id in result.created:
                        self.fragmentation += 1

                self.identities[entity_id] = track.id

            if not evaluate:
                continue

            if track.established:
                if entity_id in represented:
                    self.duplicates += 1

                represented.add(entity_id)

            error = position.distance_to(truth[entity_id]) ** 2

            if track.visible:
                self.visible_count += 1
                self.visible_errors.append(error)

            elif track.established:
                self.missing_errors.append(error)

        if evaluate:
            self.covered += len(represented)

    def report(self, label):
        print(label)

        print(f"  Coverage: {self.coverage:.2%}")

        print(f"  Visible observations: {self.visible_count}/{self.expected_visible}")

        print(f"  Identity switches: {self.switches}")

        print(f"  Fragmentation: {self.fragmentation}")

        print(f"  Duplicate tracks: {self.duplicates}")

        print(f"  Created: {self.created}")
        print(f"  Recovered: {self.recovered}")
        print(f"  Lost: {self.lost}")

        print(f"  Visible position RMSE: {self.visible_rmse:.4f} px")

        print(f"  Missing position RMSE: {self.missing_rmse:.4f} px")

        print(f"  Median update: {self.median_latency:.4f} ms")


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    geometric: Metrics
    motion: Metrics
    assignment: str


def experiment(
    count=50,
    frames=300,
    jitter=5,
    dropout=0.1,
    speed=0.0,
    process_noise=0.1,
    gate_probability=0.99,
    max_misses=5,
    maneuver=False,
    seed=42,
    assignment="greedy",
    verbose=True,
):
    rng = Random(seed)

    variance = max(
        1.0,
        jitter * (jitter + 1) / 3.0,
    )

    lifecycle = TrackingConfig(
        min_hits=2,
        max_misses=max_misses,
        tentative_max_misses=1,
    )

    baseline = EntityTracker(lifecycle)

    motion = MotionEntityTracker(
        MotionTrackingConfig(
            tracking=lifecycle,
            kalman=KalmanConfig(
                measurement_variance=variance,
                acceleration_variance=process_noise,
                initial_position_variance=variance,
                initial_velocity_variance=100.0,
            ),
            association=MotionAssociationConfig(
                gate_probability=gate_probability,
                assignment=assignment,
            ),
            max_position_uncertainty=100.0,
        )
    )

    positions = {
        i + 1: [
            float(100 + (i % 10) * 48),
            float(100 + (i // 10) * 48),
        ]
        for i in range(count)
    }

    velocity = Point(
        speed,
        -speed / 2.0,
    )

    geometric_metrics = Metrics()
    motion_metrics = Metrics()

    warmup = 20

    for frame in range(frames):
        if maneuver and frame == frames // 2:
            velocity = Point(
                -velocity.x,
                -velocity.y,
            )

        detections = []
        truth = {}

        for entity_id, position in positions.items():
            position[0] += velocity.x
            position[1] += velocity.y

            truth[entity_id] = Point(
                position[0] + 15.0,
                position[1] + 15.0,
            )

            if frame >= warmup and rng.random() < dropout:
                continue

            detections.append(
                observation(
                    entity_id,
                    position[0] + rng.randint(-jitter, jitter),
                    position[1] + rng.randint(-jitter, jitter),
                )
            )

        rng.shuffle(detections)

        detection_ids = {detection.id for detection in detections}

        start = perf_counter_ns()

        geometric_result = baseline.update(detections)

        geometric_elapsed = (perf_counter_ns() - start) / 1e6

        start = perf_counter_ns()

        motion_result = motion.update(detections)

        motion_elapsed = (perf_counter_ns() - start) / 1e6

        evaluate = frame >= warmup

        geometric_metrics.update(
            geometric_result,
            truth,
            detection_ids,
            geometric_elapsed,
            evaluate=evaluate,
        )

        motion_metrics.update(
            motion_result,
            truth,
            detection_ids,
            motion_elapsed,
            motion=True,
            evaluate=evaluate,
        )

    if verbose:
        print(f"Entities: {count}")
        print(f"Frames: {frames}")
        print(f"Jitter: +/- {jitter} px")
        print(f"Dropout: {dropout:.0%}")
        print(f"Speed X: {speed} px/frame")

        print(f"Measurement variance: {variance:.4f}")

        print(f"Process variance: {process_noise}")

        print(f"Gate probability: {gate_probability:.1%}")

        print(f"Max misses: {max_misses}")
        print(f"Maneuver: {maneuver}")

        print(f"Assignment strategy: {assignment}")

        geometric_metrics.report("GEOMETRIC TRACKER")

        motion_metrics.report("KALMAN TRACKER")

        print(
            f"Identity switch reduction: "
            f"{geometric_metrics.switches - motion_metrics.switches}"
        )

        print()

    return ExperimentResult(
        geometric=geometric_metrics,
        motion=motion_metrics,
        assignment=assignment,
    )


def compare_assignment(
    label,
    **parameters,
):
    print(f"========== {label} ==========")

    greedy = experiment(
        **parameters,
        assignment="greedy",
        verbose=False,
    )

    optimal = experiment(
        **parameters,
        assignment="optimal",
        verbose=False,
    )

    for name, value in parameters.items():
        print(f"{name}: {value}")

    print()

    greedy.geometric.report("GEOMETRIC TRACKER")

    greedy.motion.report("KALMAN + GREEDY")

    optimal.motion.report("KALMAN + HUNGARIAN")

    g = greedy.motion
    o = optimal.motion

    switch_reduction = g.switches - o.switches

    fragmentation_reduction = g.fragmentation - o.fragmentation

    duplicate_reduction = g.duplicates - o.duplicates

    latency_ratio = o.median_latency / max(g.median_latency, 1e-12)

    print("ASSIGNMENT COMPARISON")

    print(f"  Identity switch reduction: {switch_reduction}")

    if g.switches > 0:
        percentage = switch_reduction / g.switches * 100.0

        print(f"  Identity switch improvement: {percentage:.2f}%")

    print(f"  Fragmentation reduction: {fragmentation_reduction}")

    print(f"  Duplicate track reduction: {duplicate_reduction}")

    print(f"  Coverage difference: {(o.coverage - g.coverage) * 100:+.4f} pp")

    print(f"  Visible RMSE difference: {o.visible_rmse - g.visible_rmse:+.4f} px")

    print(f"  Missing RMSE difference: {o.missing_rmse - g.missing_rmse:+.4f} px")

    print(f"  Runtime multiplier: {latency_ratio:.3f}x")

    print()

    return greedy, optimal


def assignment_comparison():
    scenarios = (
        (
            "LOW NOISE",
            {
                "jitter": 5,
            },
        ),
        (
            "MODERATE NOISE",
            {
                "jitter": 15,
            },
        ),
        (
            "HIGH NOISE",
            {
                "jitter": 20,
            },
        ),
        (
            "EXTREME NOISE",
            {
                "jitter": 30,
            },
        ),
        (
            "FAST MOVEMENT",
            {
                "jitter": 5,
                "speed": 20,
            },
        ),
        (
            "VERY FAST MOVEMENT",
            {
                "jitter": 5,
                "speed": 40,
            },
        ),
        (
            "HEAVY OCCLUSION",
            {
                "jitter": 10,
                "speed": 5,
                "dropout": 0.5,
                "max_misses": 10,
            },
        ),
        (
            "SUDDEN REVERSAL",
            {
                "jitter": 5,
                "speed": 10,
                "maneuver": True,
            },
        ),
    )

    greedy_switches = 0
    optimal_switches = 0

    greedy_wins = 0
    optimal_wins = 0
    ties = 0

    for label, parameters in scenarios:
        greedy, optimal = compare_assignment(
            label,
            **parameters,
        )

        g = greedy.motion.switches
        o = optimal.motion.switches

        greedy_switches += g
        optimal_switches += o

        if g < o:
            greedy_wins += 1
        elif o < g:
            optimal_wins += 1
        else:
            ties += 1

    print("========== ASSIGNMENT SUMMARY ==========")

    print(f"Greedy identity switches: {greedy_switches}")

    print(f"Hungarian identity switches: {optimal_switches}")

    reduction = greedy_switches - optimal_switches

    print(f"Total switch reduction: {reduction}")

    if greedy_switches > 0:
        print(f"Overall switch improvement: {reduction / greedy_switches:.2%}")

    print(f"Greedy wins: {greedy_wins}")
    print(f"Hungarian wins: {optimal_wins}")
    print(f"Ties: {ties}")
    print()


def gating_comparison():
    scenarios = (
        (
            "STATIONARY LOW NOISE",
            {
                "jitter": 5,
            },
        ),
        (
            "STATIONARY MODERATE NOISE",
            {
                "jitter": 15,
            },
        ),
        (
            "MOVING OBJECTS",
            {
                "jitter": 5,
                "speed": 20,
            },
        ),
        (
            "HEAVY OCCLUSION",
            {
                "jitter": 10,
                "speed": 5,
                "dropout": 0.5,
                "max_misses": 10,
            },
        ),
    )

    for label, parameters in scenarios:
        print(f"========== {label} ==========")

        for probability in (
            0.95,
            0.99,
            0.999,
            0.9999,
        ):
            for strategy in (
                "greedy",
                "optimal",
            ):
                result = experiment(
                    **parameters,
                    gate_probability=probability,
                    assignment=strategy,
                    verbose=False,
                )

                metrics = result.motion

                print(
                    f"Gate: {probability:.4%} | "
                    f"Assignment: {strategy:7s} | "
                    f"Switches: {metrics.switches:5d} | "
                    f"Fragments: {metrics.fragmentation:4d} | "
                    f"Coverage: {metrics.coverage:.2%} | "
                    f"RMSE: {metrics.visible_rmse:.3f} px | "
                    f"Latency: {metrics.median_latency:.3f} ms"
                )

        print()


def baseline_experiments():
    print("========== TRACKING NOISE ==========")

    for jitter in (0, 5, 10, 15, 20, 25, 30):
        experiment(jitter=jitter)

    print("========== MOVING OBJECTS ==========")

    for speed in (0, 5, 10, 20, 30, 40):
        experiment(
            jitter=5,
            speed=speed,
        )

    print("========== DROPOUT ROBUSTNESS ==========")

    for dropout in (
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.7,
    ):
        experiment(
            jitter=10,
            dropout=dropout,
            speed=5,
        )

    print("========== SUDDEN MANEUVERS ==========")

    for process_noise in (
        0.01,
        0.1,
        1.0,
        10.0,
    ):
        experiment(
            jitter=5,
            speed=10,
            process_noise=process_noise,
            maneuver=True,
        )

    print("========== OCCLUSION TOLERANCE ==========")

    for max_misses in (
        5,
        10,
        20,
    ):
        experiment(
            jitter=5,
            speed=5,
            dropout=0.5,
            max_misses=max_misses,
        )

    print("========== TRACKING SCALABILITY ==========")

    for count in (
        5,
        10,
        25,
        50,
        100,
        200,
    ):
        experiment(
            count=count,
            frames=150,
            jitter=5,
        )


def main():
    parser = argparse.ArgumentParser(description="YEET motion tracking experiments")

    parser.add_argument(
        "--mode",
        choices=(
            "assignment",
            "baseline",
            "gating",
            "all",
        ),
        default="assignment",
    )

    args = parser.parse_args()

    if args.mode in ("baseline", "all"):
        baseline_experiments()

    if args.mode in ("assignment", "all"):
        assignment_comparison()

    if args.mode in ("gating", "all"):
        gating_comparison()


if __name__ == "__main__":
    main()
