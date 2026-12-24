import argparse
import json
import select
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import monotonic, perf_counter, sleep

import cv2
from evaluate_hybrid_proposals import evaluate_frame

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.planning.world_shadow import WorldShadow
from yeet.vision.detectors.species_router import route_species
from yeet.vision.production import create_production_perception
from yeet.vision.routed_world import apply_routed_observations
from yeet.world.state import WorldPhase


def receive(worker, timeout=30.0):
    if worker.stdout is None:
        raise RuntimeError("Worker stdout unavailable")

    readable, _, _ = select.select(
        [worker.stdout],
        [],
        [],
        timeout,
    )

    if not readable:
        raise TimeoutError("Inference worker timed out")

    line = worker.stdout.readline()

    if not line:
        raise RuntimeError("Inference worker exited")

    return json.loads(line)


def infer(worker, image):
    if worker.stdin is None:
        raise RuntimeError("Worker stdin unavailable")

    worker.stdin.write(json.dumps({"image": str(image)}) + "\n")

    worker.stdin.flush()

    return receive(worker)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/center_detector/day12_adapted_v2/adapted.pt"),
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detection/live_routed/v1"),
    )

    args = parser.parse_args()

    if args.frames <= 0 or args.interval < 0:
        parser.error("Invalid live session configuration")

    engine = create_production_perception(
        templates=Path("data/templates"),
        sprites=Path("data/assets/game_sprites"),
        refined=True,
        include_blocks=True,
    )

    worker = subprocess.Popen(
        [
            "data/ml-env/bin/python",
            "-u",
            "scripts/learned_perception_worker.py",
            str(args.checkpoint),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    results = []
    shadow = None

    try:
        ready = receive(worker, timeout=60.0)

        print("========== LIVE ROUTED PERCEPTION ==========")
        print(f"Worker device: {ready['device']}")
        print(f"Requested frames: {args.frames}")
        print("Execution policy: SHADOW ONLY")

        window = focus_game_window()

        sleep(1.0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.ppm"

            for index in range(1, args.frames + 1):
                started = perf_counter()

                image = capture_frame(window)
                timestamp = monotonic()

                if not cv2.imwrite(str(path), image):
                    raise OSError("Unable to encode frame")

                neural_started = perf_counter()

                learned = infer(worker, path)

                neural_ms = (perf_counter() - neural_started) * 1000

                hybrid = evaluate_frame(
                    engine,
                    image,
                    learned,
                )

                if hybrid is None:
                    print(f"[{index:02d}] Slingshot unavailable")
                    break

                entities = route_species(
                    learned["entities"],
                    hybrid["hybrid"],
                )

                baseline = engine.analyze(
                    image,
                    frame_id=index,
                    timestamp=timestamp,
                    phase=WorldPhase.PLAYING,
                )

                state = apply_routed_observations(
                    baseline,
                    entities,
                    settled=True,
                )

                if shadow is None and state.ready_to_plan:
                    shadow = WorldShadow(
                        "live_shadow",
                        state,
                    )

                elif shadow is not None:
                    shadow.observe(state)

                world = shadow.to_dict() if shadow is not None else None

                loaded = state.loaded_bird

                elapsed = (perf_counter() - started) * 1000

                row = {
                    "frame": index,
                    "birds": state.bird_count,
                    "pigs": state.pig_count,
                    "blocks": state.block_count,
                    "loaded": (loaded.species.value if loaded is not None else None),
                    "neural_ms": neural_ms,
                    "total_ms": elapsed,
                    "world": world,
                    "execution_authorized": False,
                }

                results.append(row)

                print(
                    f"[{index:02d}] "
                    f"birds={row['birds']} "
                    f"pigs={row['pigs']} "
                    f"blocks={row['blocks']} "
                    f"loaded={row['loaded']} "
                    f"neural={neural_ms:.2f}ms "
                    f"total={elapsed:.2f}ms",
                    flush=True,
                )

                sleep(args.interval)

    finally:
        worker.terminate()

        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()

        if worker.stdin is not None:
            worker.stdin.close()

        if worker.stdout is not None:
            worker.stdout.close()

        args.output.mkdir(
            parents=True,
            exist_ok=True,
        )

        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\n========== LIVE SESSION SUMMARY ==========")
    print(f"Frames analyzed: {len(results)}")

    if results:
        print(f"Neural median: {median(row['neural_ms'] for row in results):.3f}ms")

        print(f"Total median: {median(row['total_ms'] for row in results):.3f}ms")

    print(f"World initialized: {shadow is not None}")
    print(f"Output: {args.output}")
    print("Execution policy: SHADOW ONLY")


if __name__ == "__main__":
    main()
