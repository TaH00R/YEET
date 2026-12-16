import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cv2

from yeet.vision.outcome import OutcomeAction, OutcomeEvaluator
from yeet.vision.result_completion import ResultCompletionDetector
from yeet.vision.score import ScoreRecognizer
from yeet.vision.stars import StarRecognizer
from yeet.vision.state import GameState, GameStateDetector


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("data/templates"),
    )

    parser.add_argument(
        "--digits",
        type=Path,
        default=Path("data/calibration/score_digits/train"),
    )

    parser.add_argument(
        "--stabilized",
        action="store_true",
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--expected-state",
        choices=[state.value for state in GameState],
    )

    parser.add_argument(
        "--expected-action",
        choices=[action.value for action in OutcomeAction],
    )

    parser.add_argument(
        "--expected-stars",
        type=int,
        choices=[1, 2, 3],
    )

    parser.add_argument(
        "--expected-score",
        type=int,
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    frame = cv2.imread(str(args.image))

    if frame is None:
        raise RuntimeError(f"Cannot read {args.image}")

    evaluator = OutcomeEvaluator(
        detector=GameStateDetector(args.templates),
        completion=ResultCompletionDetector(args.templates / "result_best.png"),
        stars=StarRecognizer(),
        score=ScoreRecognizer.from_directory(args.digits),
    )

    result = evaluator.evaluate(
        frame,
        stabilized=args.stabilized,
    )

    timings = []

    for _ in range(args.iterations):
        start = perf_counter_ns()

        current = evaluator.evaluate(
            frame,
            stabilized=args.stabilized,
        )

        timings.append((perf_counter_ns() - start) / 1e6)

        assert current == result

    print("========== OUTCOME ==========")
    print(json.dumps(result.to_dict(), indent=2))

    print("\n========== PERFORMANCE ==========")
    print(f"Iterations: {args.iterations}")
    print(f"Median: {median(timings):.3f} ms")

    timings.sort()

    index = min(
        len(timings) - 1,
        round(0.95 * (len(timings) - 1)),
    )

    print(f"P95: {timings[index]:.3f} ms")

    checks = (
        (
            "State",
            args.expected_state,
            result.state.value,
        ),
        (
            "Action",
            args.expected_action,
            result.action.value,
        ),
        (
            "Stars",
            args.expected_stars,
            result.stars,
        ),
        (
            "Score",
            args.expected_score,
            result.score,
        ),
    )

    print("\n========== VALIDATION ==========")

    for name, expected, actual in checks:
        if expected is None:
            continue

        correct = expected == actual

        print(f"{name}: Expected={expected} | Actual={actual} | Correct={correct}")

        assert correct, f"{name} mismatch"


if __name__ == "__main__":
    main()
