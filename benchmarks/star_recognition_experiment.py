from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.result_completion import (
    ResultCompletionDetector,
)
from yeet.vision.result_stability import star_coverages
from yeet.vision.stars import StarRecognizer
from yeet.vision.state import GameStateDetector

SOURCES = (
    (
        "reference_victory",
        Path("data/references/states/victory.png"),
        2,
    ),
    (
        "reference_defeat",
        Path("data/references/states/defeat.png"),
        None,
    ),
    (
        "recovery_001",
        Path("data/gameplay/recovery_shot_001/result.png"),
        None,
    ),
    (
        "recovery_002",
        Path("data/gameplay/recovery_shot_002/result.png"),
        None,
    ),
    (
        "stability_initial",
        Path("data/gameplay/stability_20261216_065914/result_initial.png"),
        None,
    ),
    (
        "stability_final",
        Path("data/gameplay/stability_20261216_065914/result.png"),
        2,
    ),
)


def main():
    detector = GameStateDetector()
    completion = ResultCompletionDetector()
    recognizer = StarRecognizer()

    correct = 0
    latencies = []

    for name, path, expected in SOURCES:
        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"Cannot read {path}")

        state = detector.detect(frame).state

        completion_score = completion.confidence(frame)
        finalized = completion_score >= completion.threshold

        coverage = star_coverages(frame)

        result = recognizer.recognize_coverages(
            coverage,
            state=state,
            stabilized=finalized,
        )

        timings = []

        for _ in range(100):
            start = perf_counter_ns()

            recognizer.recognize(
                frame,
                state=state,
                stabilized=completion.detected(frame),
            )

            timings.append((perf_counter_ns() - start) / 1e6)

        latency = median(timings)
        latencies.append(latency)

        success = result.count == expected
        correct += success

        print(f"\n========== {name.upper()} ==========")
        print(f"State: {state.value}")
        print(f"Completion confidence: {completion_score:.6f}")
        print(f"Completion detected: {finalized}")

        for index, value in enumerate(coverage, 1):
            print(f"Star {index}: {value:.4%}")

        print(f"Expected: {expected}")
        print(f"Recognized: {result.count}")
        print(f"Reason: {result.reason}")
        print(f"Mastered: {result.mastered}")
        print(f"Correct: {success}")
        print(f"Median: {latency:.3f} ms")
        print(f"P95: {np.percentile(timings, 95):.3f} ms")

    print("\n========== SUMMARY ==========")
    print(f"Correct: {correct}/{len(SOURCES)}")
    print(f"Accuracy: {correct / len(SOURCES):.2%}")
    print(f"Median latency: {median(latencies):.3f} ms")

    if correct != len(SOURCES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
