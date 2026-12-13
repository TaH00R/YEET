import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotDetector,
)
from yeet.vision.perception import PerceptionEngine
from yeet.vision.session import PerceptionSession
from yeet.vision.slingshot_cache import (
    SlingshotCache,
    SlingshotCacheConfig,
)
from yeet.world.state import WorldPhase


def summarize(timings):
    median = float(np.median(timings))

    return {
        "samples": len(timings),
        "median_ms": median,
        "mean_ms": float(np.mean(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "p99_ms": float(np.percentile(timings, 99)),
        "fps_equivalent": 1000 / median,
    }


def measure(operation, iterations):
    timings = []

    for index in range(iterations):
        start = perf_counter_ns()

        operation(index)

        timings.append((perf_counter_ns() - start) / 1e6)

    return summarize(timings)


def translate(image, dx, dy):
    height, width = image.shape[:2]

    matrix = np.array(
        [
            [1, 0, dx],
            [0, 1, dy],
        ],
        dtype=np.float32,
    )

    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_REPLICATE,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        default=Path("data/screenshots/first_frame.png"),
    )

    parser.add_argument(
        "--template",
        type=Path,
        default=Path("data/templates/slingshot.png"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/cache"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=120,
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    image = cv2.imread(str(args.image))
    template = cv2.imread(str(args.template))

    if image is None or template is None:
        raise RuntimeError("Failed to load image or template")

    detector = AdaptiveSlingshotDetector(template)

    known = detector.detect(image)

    if known is None:
        raise RuntimeError("Initial localization failed")

    engine = PerceptionEngine(detector)

    cache = SlingshotCache(
        SlingshotCacheConfig(
            max_reuses=args.iterations + 10,
            max_age=3600,
        )
    )

    cache.store(
        image,
        known,
        context="benchmark",
        timestamp=0.0,
    )

    for _ in range(5):
        engine.analyze(
            image,
            frame_id=0,
            timestamp=0.0,
            phase=WorldPhase.PLAYING,
        )

    for _ in range(5):
        cache.lookup(
            image,
            context="benchmark",
            timestamp=0.0,
        )

    lookup_result = measure(
        lambda index: cache.lookup(
            image,
            context="benchmark",
            timestamp=index / 60,
        ),
        args.iterations,
    )

    full_result = measure(
        lambda index: engine.analyze(
            image,
            frame_id=index,
            timestamp=index / 60,
            phase=WorldPhase.PLAYING,
        ),
        args.iterations,
    )

    session = PerceptionSession(engine)
    reasons = Counter()
    hit_timings = []
    refresh_timings = []
    timings = []

    for index in range(args.iterations):
        start = perf_counter_ns()

        state = session.analyze(
            image,
            frame_id=index,
            timestamp=index / 60,
            context="benchmark",
            phase=WorldPhase.PLAYING,
        )

        elapsed = (perf_counter_ns() - start) / 1e6

        timings.append(elapsed)

        if session.last_decision is not None:
            reasons[session.last_decision.reason.value] += 1

        if state.slingshot is None:
            raise RuntimeError("Unexpected localization failure")

        if state.slingshot.reused:
            hit_timings.append(elapsed)

        else:
            refresh_timings.append(elapsed)

    movement_results = []

    for dx, dy in (
        (0, 0),
        (1, 0),
        (2, 0),
        (5, 0),
        (10, 0),
        (20, 0),
        (40, 0),
        (0, 5),
        (0, 10),
        (0, 20),
    ):
        movement_cache = SlingshotCache()

        movement_cache.store(
            image,
            known,
            context="movement",
            timestamp=0.0,
        )

        shifted = translate(image, dx, dy)

        result = movement_cache.lookup(
            shifted,
            context="movement",
            timestamp=0.1,
        )

        movement_results.append(
            {
                "dx": dx,
                "dy": dy,
                "hit": result.hit,
                "reason": result.reason.value,
                "global_difference": result.global_difference,
                "local_difference": result.local_difference,
            }
        )

    session_result = summarize(timings)

    results = {
        "lookup": lookup_result,
        "full_perception": full_result,
        "session": session_result,
        "session_cache_hits": (summarize(hit_timings) if hit_timings else None),
        "session_refreshes": (summarize(refresh_timings) if refresh_timings else None),
        "cache_stats": {
            **asdict(session.cache.stats),
            "hit_rate": session.cache.stats.hit_rate,
        },
        "cache_reasons": dict(reasons),
        "median_speedup": (full_result["median_ms"] / session_result["median_ms"]),
        "movement_experiment": movement_results,
    }

    print(json.dumps(results, indent=2))

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (args.output / "results.json").write_text(
        json.dumps(
            results,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
