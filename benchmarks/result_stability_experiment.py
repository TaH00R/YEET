from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.result_stability import (
    ResultStabilityConfig,
    ResultStabilizer,
    result_changed_ratio,
    star_coverages,
)
from yeet.vision.state import GameState, GameStateDetector


class VirtualClock:
    def __init__(self):
        self.time = 0.0

    def __call__(self):
        return self.time

    def sleep(self, duration):
        self.time += duration


def main():
    detector = GameStateDetector()

    sources = {
        "reference_victory": (
            Path("data/references/states/victory.png"),
            True,
        ),
        "reference_defeat": (
            Path("data/references/states/defeat.png"),
            False,
        ),
        "recovery_001": (
            Path("data/gameplay/recovery_shot_001/result.png"),
            False,
        ),
        "recovery_002": (
            Path("data/gameplay/recovery_shot_002/result.png"),
            False,
        ),
    }

    config = ResultStabilityConfig(
        min_wait=0.5,
        timeout=2,
        poll_interval=0.1,
    )

    stabilizer = ResultStabilizer(config)

    correct = 0

    for name, (path, expected) in sources.items():
        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"Cannot read {path}")

        state = detector.detect(frame).state
        coverage = star_coverages(frame)

        clock = VirtualClock()

        try:
            stabilizer.wait(
                lambda frame=frame: frame,
                is_victory=lambda image: (
                    detector.detect(image).state is GameState.VICTORY
                ),
                clock=clock,
                sleeper=clock.sleep,
            )

            accepted = True

        except (RuntimeError, TimeoutError):
            accepted = False

        timings = []

        for _ in range(100):
            start = perf_counter_ns()

            star_coverages(frame)

            result_changed_ratio(
                frame,
                frame,
                config.pixel_threshold,
            )

            timings.append((perf_counter_ns() - start) / 1e6)

        success = accepted == expected
        correct += success

        print(f"\n========== {name.upper()} ==========")
        print(f"State: {state.value}")

        for index, value in enumerate(coverage, 1):
            print(f"Star {index}: {value:.4%}")

        print(f"Expected acceptance: {expected}")
        print(f"Accepted: {accepted}")
        print(f"Correct: {success}")
        print(f"Median: {median(timings):.3f} ms")
        print(f"P95: {np.percentile(timings, 95):.3f} ms")

    print("\n========== SUMMARY ==========")
    print(f"Correct: {correct}/{len(sources)}")
    print(f"Accuracy: {correct / len(sources):.2%}")

    if correct != len(sources):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
