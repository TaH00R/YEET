import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.state import (
    GameState,
    GameStateDetector,
)


def confidence(match):
    if match is None:
        return None

    return match.confidence


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--references",
        type=Path,
        default=Path("data/references/states"),
    )

    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("data/templates"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/extended_states"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    detector = GameStateDetector(args.templates)

    states = (
        GameState.PLAYING,
        GameState.PAUSED,
        GameState.TRANSITION,
        GameState.VICTORY,
        GameState.DEFEAT,
    )

    results = []

    for expected in states:
        source = args.references / f"{expected.value}.png"

        frame = cv2.imread(str(source))

        if frame is None:
            raise RuntimeError(f"Cannot read {source}")

        detection = detector.detect(frame)

        timings = []

        for _ in range(args.iterations):
            start = perf_counter_ns()

            detector.detect(frame)

            timings.append((perf_counter_ns() - start) / 1e6)

        correct = detection.state is expected

        scores = {
            "resume": confidence(detection.resume),
            "pause": confidence(detection.pause),
            "victory": confidence(detection.victory),
            "defeat": confidence(detection.defeat),
            "transition": confidence(detection.transition),
        }

        result = {
            "expected": expected.value,
            "predicted": detection.state.value,
            "correct": correct,
            "scores": scores,
            "median_ms": median(timings),
            "p95_ms": float(np.percentile(timings, 95)),
            "p99_ms": float(np.percentile(timings, 99)),
        }

        results.append(result)

        print(f"\n========== {expected.value.upper()} ==========")

        print(f"Expected: {expected.value}")
        print(f"Detected: {detection.state.value}")

        for name, score in scores.items():
            value = "Unavailable" if score is None else f"{score:.6f}"

            print(f"{name:12s}: {value}")

        print(f"Correct: {correct}")
        print(f"Median: {result['median_ms']:.3f} ms")
        print(f"P95: {result['p95_ms']:.3f} ms")
        print(f"P99: {result['p99_ms']:.3f} ms")

    correct_count = sum(result["correct"] for result in results)

    accuracy = correct_count / len(results)

    summary = {
        "screens": len(results),
        "correct": correct_count,
        "accuracy": accuracy,
        "median_latency_ms": median(result["median_ms"] for result in results),
        "results": results,
    }

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (args.output / "results.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== SUMMARY ==========")
    print(f"Screens: {len(results)}")
    print(f"Correct: {correct_count}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Median latency: {summary['median_latency_ms']:.3f} ms")
    print(f"Results: {args.output}")

    if correct_count != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
