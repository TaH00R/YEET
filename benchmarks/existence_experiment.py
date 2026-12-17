from math import fsum, log, log1p
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.world.existence import (
    ExistenceEvidence,
    ExistenceFilter,
    count_distribution,
    count_variance,
    expected_count,
)


def detection_experiment():
    model = ExistenceFilter()

    for prior in (0.01, 0.1, 0.3, 0.6, 0.9):
        belief = model.initialize(prior)

        print(f"Initial probability: {prior:.2%}")

        for index in range(1, 6):
            belief = model.update(
                belief,
                ExistenceEvidence.DETECTED,
            )

            print(
                f"  Detection {index}: "
                f"{belief.probability:.6%} | "
                f"{model.status(belief).value}"
            )

        print()


def visibility_experiment():
    model = ExistenceFilter()

    for visibility in (
        0.0,
        0.1,
        0.25,
        0.5,
        0.75,
        1.0,
    ):
        belief = model.initialize(0.99)

        print(f"Visibility: {visibility:.0%}")

        for frame in range(1, 21):
            belief = model.update(
                belief,
                ExistenceEvidence.MISSING,
                visibility=visibility,
            )

            if frame in (1, 2, 5, 10, 20):
                print(
                    f"  Missing {frame:2d}: "
                    f"{belief.probability:.6%} | "
                    f"{model.status(belief).value}"
                )

        print()


def recovery_experiment():
    model = ExistenceFilter()

    for visibility in (0.1, 0.5, 1.0):
        belief = model.initialize(0.99)

        for _ in range(20):
            belief = model.update(
                belief,
                ExistenceEvidence.MISSING,
                visibility=visibility,
            )

        print(f"Missing visibility: {visibility:.0%}")

        print(f"After 20 missing observations: {belief.probability:.6%}")

        for index in range(1, 11):
            belief = model.update(
                belief,
                ExistenceEvidence.DETECTED,
            )

            print(f"  Recovery {index:2d}: {belief.probability:.6%}")

            if belief.probability >= 0.95:
                print(f"Recovered after {index} detections")
                break

        print()


def destruction_experiment():
    model = ExistenceFilter()

    for reliability in (
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
    ):
        belief = model.initialize(0.99)

        print(f"Reliability: {reliability:.0%}")

        for index in range(1, 6):
            belief = model.update(
                belief,
                ExistenceEvidence.DESTRUCTION,
                reliability=reliability,
            )

            print(
                f"  Evidence {index}: "
                f"{belief.probability:.6%} | "
                f"{model.status(belief).value}"
            )

        print()


def brier_loss(probability, actual):
    return (probability - float(actual)) ** 2


def binary_cross_entropy(probability, actual):
    probability = min(
        1.0 - 1e-12,
        max(1e-12, probability),
    )

    return -log(probability) if actual else -log1p(-probability)


def calibration_experiment(
    trials=5000,
    observations=10,
    visibility=1.0,
    seed=42,
):
    rng = Random(seed)
    model = ExistenceFilter()

    bayesian_brier = []
    bayesian_bce = []

    latest_brier = []
    latest_bce = []

    correct = 0
    baseline_correct = 0

    for _ in range(trials):
        exists = rng.random() < model.config.initial_probability

        belief = model.initialize()

        detection_probability = (
            model.config.detection_probability
            if exists
            else model.config.false_positive_probability
        )

        for _ in range(observations):
            detected = rng.random() < visibility * detection_probability

            evidence = (
                ExistenceEvidence.DETECTED if detected else ExistenceEvidence.MISSING
            )

            belief = model.update(
                belief,
                evidence,
                visibility=visibility,
            )

        latest_probability = 0.95 if detected else 0.05

        probability = belief.probability

        bayesian_brier.append(brier_loss(probability, exists))

        latest_brier.append(
            brier_loss(
                latest_probability,
                exists,
            )
        )

        bayesian_bce.append(
            binary_cross_entropy(
                probability,
                exists,
            )
        )

        latest_bce.append(
            binary_cross_entropy(
                latest_probability,
                exists,
            )
        )

        correct += (probability >= 0.5) == exists

        baseline_correct += detected == exists

    print(f"Trials: {trials}")
    print(f"Observations: {observations}")
    print(f"Visibility: {visibility:.0%}")

    print(f"Latest detection accuracy: {baseline_correct / trials:.2%}")

    print(f"Bayesian accuracy: {correct / trials:.2%}")

    print(f"Latest detection Brier score: {fsum(latest_brier) / trials:.6f}")

    print(f"Bayesian Brier score: {fsum(bayesian_brier) / trials:.6f}")

    print(f"Latest detection BCE: {fsum(latest_bce) / trials:.6f}")

    print(f"Bayesian BCE: {fsum(bayesian_bce) / trials:.6f}")

    print()


def count_experiment():
    scenarios = (
        (
            "ALL CERTAIN",
            [1.0, 1.0, 1.0, 1.0],
        ),
        (
            "MIXED CONFIDENCE",
            [0.99, 0.95, 0.8, 0.2],
        ),
        (
            "HIGH UNCERTAINTY",
            [0.5, 0.5, 0.5, 0.5],
        ),
        (
            "NEAR VICTORY",
            [0.1, 0.05, 0.01],
        ),
    )

    for label, probabilities in scenarios:
        result = count_distribution(probabilities)

        print(label)
        print(f"Entities: {len(probabilities)}")

        print(f"Expected count: {result.expected_count:.6f}")

        print(f"Most likely count: {result.most_likely_count}")

        print(f"Count variance: {result.variance:.6f}")

        print(f"Probability empty: {result.probability_empty:.6%}")

        for count, probability in enumerate(result.probabilities):
            print(f"  P(N={count}): {probability:.6%}")

        print()


def throughput_experiment():
    rng = Random(42)
    model = ExistenceFilter()

    print("EXISTENCE UPDATE PERFORMANCE")

    for count in (10, 50, 100, 200, 500, 1000):
        beliefs = [model.initialize(rng.random()) for _ in range(count)]

        timings = []

        for _ in range(100):
            start = perf_counter_ns()

            beliefs = [
                model.update(
                    belief,
                    ExistenceEvidence.DETECTED,
                )
                for belief in beliefs
            ]

            elapsed = (perf_counter_ns() - start) / 1e6

            timings.append(elapsed)

        latency = median(timings)

        print(
            f"Entities: {count:4d} | "
            f"Median: {latency:.4f} ms | "
            f"Updates/s: "
            f"{count * 1000 / latency:,.0f}"
        )

    print()
    print("COUNT DISTRIBUTION PERFORMANCE")

    for count in (5, 10, 25, 50, 100, 200, 500):
        probabilities = [rng.random() for _ in range(count)]

        timings = []

        for _ in range(30):
            start = perf_counter_ns()

            result = count_distribution(probabilities)

            elapsed = (perf_counter_ns() - start) / 1e6

            timings.append(elapsed)

        mean_error = abs(result.expected_count - expected_count(probabilities))

        variance_error = abs(result.variance - count_variance(probabilities))

        print(
            f"Entities: {count:3d} | "
            f"Median: {median(timings):.4f} ms | "
            f"Mean error: {mean_error:.3e} | "
            f"Variance error: {variance_error:.3e}"
        )


def main():
    print("========== POSITIVE EVIDENCE ==========")
    detection_experiment()

    print("========== VISIBILITY ==========")
    visibility_experiment()

    print("========== BELIEF RECOVERY ==========")
    recovery_experiment()

    print("========== DESTRUCTION EVIDENCE ==========")
    destruction_experiment()

    print("========== PROBABILISTIC CALIBRATION ==========")

    for visibility in (0.1, 0.3, 0.5, 0.75, 1.0):
        calibration_experiment(
            visibility=visibility,
        )

    print("========== OBSERVATION HISTORY ==========")

    for observations in (1, 2, 5, 10, 20):
        calibration_experiment(
            observations=observations,
            visibility=0.5,
        )

    print("========== PROBABILISTIC COUNTING ==========")
    count_experiment()

    print("========== THROUGHPUT ==========")
    throughput_experiment()


if __name__ == "__main__":
    main()
