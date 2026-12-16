from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.result_completion import (
    ResultCompletionDetector,
)
from yeet.vision.score import ScoreRecognizer
from yeet.vision.score_segmentation import (
    extract_final_score_region,
    score_mask,
)
from yeet.vision.state import GameStateDetector

SOURCES = (
    (
        "reference_victory",
        Path("data/references/states/victory.png"),
        30070,
        30070,
        "train",
    ),
    (
        "recovery_001",
        Path("data/gameplay/recovery_shot_001/result.png"),
        5133,
        None,
        "train",
    ),
    (
        "recovery_002",
        Path("data/gameplay/recovery_shot_002/result.png"),
        6619,
        None,
        "train",
    ),
    (
        "stability_initial",
        Path("data/gameplay/stability_20261216_065914/result_initial.png"),
        2025,
        None,
        "train",
    ),
    (
        "stability_final",
        Path("data/gameplay/stability_20261216_065914/result.png"),
        31870,
        31870,
        "test",
    ),
    (
        "reference_defeat",
        Path("data/references/states/defeat.png"),
        None,
        None,
        "negative",
    ),
)


def main():
    recognizer = ScoreRecognizer.from_directory(
        Path("data/calibration/score_digits/train")
    )

    detector = GameStateDetector()
    completion = ResultCompletionDetector()

    print("========== TEMPLATE BANK ==========")

    for digit, templates in sorted(recognizer.digits.templates.items()):
        print(f"Digit {digit}: {len(templates)}")

    print(f"Complete: {recognizer.digits.complete}")

    raw_correct = 0
    outcome_correct = 0
    latencies = []

    for name, path, expected_raw, expected, split in SOURCES:
        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"Cannot read {path}")

        state = detector.detect(frame).state
        finalized = completion.detected(frame)

        raw = recognizer.recognize_mask(score_mask(extract_final_score_region(frame)))

        result = recognizer.recognize(
            frame,
            state=state,
            stabilized=finalized,
        )

        timings = []

        for _ in range(100):
            start = perf_counter_ns()

            recognizer.recognize_mask(score_mask(extract_final_score_region(frame)))

            timings.append((perf_counter_ns() - start) / 1e6)

        latency = median(timings)
        latencies.append(latency)

        raw_success = raw.score == expected_raw
        outcome_success = result.score == expected

        raw_correct += raw_success
        outcome_correct += outcome_success

        print(f"\n========== {name.upper()} ==========")
        print(f"Split: {split}")
        print(f"State: {state.value}")
        print(f"Completion marker: {finalized}")
        print(f"Expected raw: {expected_raw}")
        print(f"Recognized raw: {raw.score}")
        print(f"Raw correct: {raw_success}")
        print(f"Expected outcome: {expected}")
        print(f"Recognized outcome: {result.score}")
        print(f"Outcome correct: {outcome_success}")
        print(f"Reason: {result.reason}")
        print(f"Confidence: {raw.confidence:.6f}")
        print(f"Foreground coverage: {raw.foreground_coverage:.4%}")

        for index, digit in enumerate(raw.digits):
            print(
                f"Digit {index}: {digit.digit} | "
                f"Candidate: {digit.candidate} | "
                f"Similarity: {digit.similarity:.6f} | "
                f"Margin: {digit.margin:.6f} | "
                f"Reason: {digit.reason}"
            )

        print(f"Median: {latency:.3f} ms")
        print(f"P95: {np.percentile(timings, 95):.3f} ms")

    print("\n========== SUMMARY ==========")
    print(f"Raw recognition: {raw_correct}/{len(SOURCES)}")
    print(f"Outcome recognition: {outcome_correct}/{len(SOURCES)}")
    print(f"Median latency: {median(latencies):.3f} ms")

    if raw_correct != len(SOURCES) or outcome_correct != len(SOURCES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
