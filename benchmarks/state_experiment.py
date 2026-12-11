import time
from pathlib import Path

import cv2

from yeet.vision.state import GameStateDetector


def main() -> None:
    detector = GameStateDetector()

    for name in ("paused", "playing", "level_selection"):
        path = Path("data/references") / f"{name}.png"

        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"Unable to load {path}")

        start = time.perf_counter_ns()

        result = detector.detect(frame)

        elapsed = (time.perf_counter_ns() - start) / 1_000_000

        print(f"\nREFERENCE: {name.upper()}")
        print(f"Detected: {result.state.value}")
        print(f"Resume score: {result.resume.confidence:.6f}")
        print(f"Pause score: {result.pause.confidence:.6f}")
        print(f"Resume center: {result.resume.center}")
        print(f"Pause center: {result.pause.center}")
        print(f"Detection latency: {elapsed:.3f} ms")

    print("\n========== EXPERIMENT COMPLETE ==========")


if __name__ == "__main__":
    main()
