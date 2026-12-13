import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotDetector,
)
from yeet.vision.perception import PerceptionEngine
from yeet.world.state import WorldPhase


def benchmark(operation, iterations):
    for _ in range(5):
        operation()

    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()

        operation()

        timings.append((perf_counter_ns() - start) / 1e6)

    median = float(np.median(timings))

    return {
        "median": median,
        "mean": float(np.mean(timings)),
        "p95": float(np.percentile(timings, 95)),
        "p99": float(np.percentile(timings, 99)),
        "frames_per_second": 1000 / median,
    }


def print_benchmark(name, result):
    print(f"\n{name}")

    for key, value in result.items():
        unit = "FPS" if key == "frames_per_second" else "ms"

        print(f"{key}: {value:.4f} {unit}")


def annotate(image, state):
    output = image.copy()

    for bird in state.birds:
        x, y, width, height = bird.bbox.as_tuple()

        color = (255, 0, 255) if bird.is_loaded else (0, 0, 255)

        cv2.rectangle(
            output,
            (x, y),
            (x + width - 1, y + height - 1),
            color,
            2,
        )

        label = f"{bird.species.value} {bird.status.value}"

        cv2.putText(
            output,
            label,
            (x, max(15, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    for pig in state.pigs:
        x, y, width, height = pig.bbox.as_tuple()

        cv2.rectangle(
            output,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            output,
            f"Pig {pig.id}",
            (x, max(15, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    if state.slingshot is not None:
        slingshot = state.slingshot

        x, y, width, height = slingshot.bbox.as_tuple()

        cv2.rectangle(
            output,
            (x, y),
            (x + width - 1, y + height - 1),
            (255, 180, 0),
            2,
        )

        cv2.drawMarker(
            output,
            (
                round(slingshot.anchor.x),
                round(slingshot.anchor.y),
            ),
            (255, 180, 0),
            cv2.MARKER_CROSS,
            15,
            2,
        )

    return output


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--template",
        type=Path,
        default=Path("data/templates/slingshot.png"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/perception"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    image = cv2.imread(str(args.image))
    template = cv2.imread(str(args.template))

    if image is None:
        raise RuntimeError("Failed to load image")

    if template is None:
        raise RuntimeError("Failed to load template")

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    detector = AdaptiveSlingshotDetector(template)
    engine = PerceptionEngine(detector)

    def analyze():
        return engine.analyze(
            image,
            frame_id=1,
            timestamp=0.0,
            phase=WorldPhase.PLAYING,
            standard_rules=True,
        )

    state = analyze()

    print("========== WORLD STATE ==========")
    print(f"Frame: {state.frame_id}")
    print(f"Phase: {state.phase.value}")
    print(f"Visible birds: {state.bird_count}")
    print(f"Visible pigs: {state.pig_count}")
    print(f"Remaining birds: {state.birds_remaining}")
    print(f"Blocks detected: {state.block_count}")
    print(f"Ready to plan: {state.ready_to_plan}")

    if state.loaded_bird is not None:
        print(f"Loaded bird: {state.loaded_bird.species.value}")

    if state.slingshot is not None:
        print(f"Slingshot: {state.slingshot.anchor.as_tuple()}")

        print(f"Detection method: {state.slingshot.method}")

    for pig in state.pigs:
        relative = state.relative_position(pig.center)

        print(f"\nPig {pig.id}")
        print(f"Center: {pig.center.as_tuple()}")

        if relative is not None:
            print(f"Relative: {relative.as_tuple()}")

    results = {
        "state": asdict(state),
        "bird_count": state.bird_count,
        "pig_count": state.pig_count,
        "birds_remaining": state.birds_remaining,
        "ready_to_plan": state.ready_to_plan,
        "benchmarks": {},
    }

    print("\n========== PERFORMANCE ==========")

    full = benchmark(
        analyze,
        args.iterations,
    )

    results["benchmarks"]["full"] = full

    print_benchmark("Full perception", full)

    known = detector.detect(image)

    if known is not None:
        reused = benchmark(
            lambda: engine.analyze(
                image,
                frame_id=1,
                timestamp=0.0,
                phase=WorldPhase.PLAYING,
                standard_rules=True,
                known_slingshot=known,
            ),
            args.iterations,
        )

        results["benchmarks"]["reused"] = reused

        print_benchmark(
            "Perception with reused slingshot",
            reused,
        )

        speedup = full["median"] / reused["median"]

        print(f"\nReuse speedup: {speedup:.2f}x")

    (args.output / "world_state.json").write_text(
        json.dumps(
            results,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    if not cv2.imwrite(
        str(args.output / "annotated.png"),
        annotate(image, state),
    ):
        raise RuntimeError("Failed to save visualization")

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
