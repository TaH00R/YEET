import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotDetector,
)
from yeet.vision.perception import PerceptionEngine
from yeet.world.recording import (
    StateRecorder,
    read_states,
)
from yeet.world.serialization import (
    deserialize_state,
    serialize_state,
)
from yeet.world.state import WorldPhase


def benchmark(operation, iterations):
    for _ in range(20):
        operation()

    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()

        operation()

        timings.append((perf_counter_ns() - start) / 1e3)

    return {
        "median_us": float(np.median(timings)),
        "mean_us": float(np.mean(timings)),
        "p95_us": float(np.percentile(timings, 95)),
        "p99_us": float(np.percentile(timings, 99)),
    }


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
        "--iterations",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/serialization"),
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    image = cv2.imread(str(args.image))
    template = cv2.imread(str(args.template))

    if image is None or template is None:
        raise RuntimeError("Failed to load image or template")

    detector = AdaptiveSlingshotDetector(template)

    engine = PerceptionEngine(detector)

    state = engine.analyze(
        image,
        frame_id=1,
        timestamp=0.0,
        phase=WorldPhase.PLAYING,
        standard_rules=True,
    )

    payload = serialize_state(state)

    pretty = serialize_state(
        state,
        pretty=True,
    )

    restored = deserialize_state(payload)

    if restored != state:
        raise RuntimeError("Serialization roundtrip failed")

    serialize_result = benchmark(
        lambda: serialize_state(state),
        args.iterations,
    )

    deserialize_result = benchmark(
        lambda: deserialize_state(payload),
        args.iterations,
    )

    recording_results = {}

    with TemporaryDirectory() as directory:
        directory = Path(directory)

        for flush_every in (1, 100):
            path = directory / (f"states_{flush_every}.jsonl")

            start = perf_counter_ns()

            with StateRecorder(
                path,
                flush_every=flush_every,
            ) as recorder:
                for index in range(args.iterations):
                    recorder.write(
                        replace(
                            state,
                            frame_id=index + 1,
                            timestamp=index / 60,
                        )
                    )

            write_seconds = (perf_counter_ns() - start) / 1e9

            start = perf_counter_ns()

            count = sum(1 for _ in read_states(path))

            read_seconds = (perf_counter_ns() - start) / 1e9

            if count != args.iterations:
                raise RuntimeError("Recording count mismatch")

            recording_results[str(flush_every)] = {
                "observations": count,
                "file_bytes": path.stat().st_size,
                "write_seconds": write_seconds,
                "read_seconds": read_seconds,
                "write_observations_per_second": (count / write_seconds),
                "read_observations_per_second": (count / read_seconds),
            }

    results = {
        "schema_version": 1,
        "birds": state.bird_count,
        "pigs": state.pig_count,
        "compact_bytes": len(payload.encode("utf-8")),
        "pretty_bytes": len(pretty.encode("utf-8")),
        "roundtrip_correct": restored == state,
        "serialize": serialize_result,
        "deserialize": deserialize_result,
        "recording": recording_results,
    }

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (args.output / "world_state.json").write_text(
        pretty,
        encoding="utf-8",
    )

    (args.output / "results.json").write_text(
        json.dumps(
            results,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
