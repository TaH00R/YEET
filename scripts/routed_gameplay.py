import atexit
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
from evaluate_hybrid_proposals import evaluate_frame
from live_routed_shadow import infer, receive

from yeet.vision.detectors.species_router import (
    discard_colourless_blues,
    recover_damaged_pigs,
    route_species,
)
from yeet.vision.loaded_roi import recover_loaded_roi
from yeet.vision.routed_recovery import discard_loaded_fragment, select_recovery
from yeet.vision.routed_world import apply_routed_observations
from yeet.vision.shift_consensus import predict_consensus
from yeet.vision.turned_pigs import find_turned_pigs

ROOT = Path(__file__).resolve().parents[1]


class RoutedWorker:
    def __init__(self):
        checkpoint = ROOT / ("models/center_detector/day12_adapted_v2/adapted.pt")

        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(
                    None,
                    [
                        str(ROOT / "src"),
                        os.environ.get("PYTHONPATH"),
                    ],
                )
            ),
        }

        self.process = subprocess.Popen(
            [
                str(ROOT / "data/ml-env/bin/python"),
                "-u",
                str(ROOT / "scripts/learned_perception_worker.py"),
                str(checkpoint),
            ],
            cwd=ROOT,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        self.closed = False

        atexit.register(self.close)

        try:
            ready = receive(self.process, timeout=60.0)
        except (OSError, RuntimeError, ValueError):
            self.close()
            raise

        print(f"Routed worker ready: {ready['device']}")

    def predict(self, image):
        if self.process.poll() is not None:
            raise RuntimeError("Routed worker exited")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.ppm"

            if not cv2.imwrite(str(path), image):
                raise OSError("Unable to encode routed frame")

            return infer(self.process, path)

    def close(self):
        if self.closed:
            return

        self.closed = True

        if self.process.poll() is None:
            self.process.terminate()

            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

        if self.process.stdin is not None:
            self.process.stdin.close()

        if self.process.stdout is not None:
            self.process.stdout.close()


@lru_cache(maxsize=1)
def get_worker():
    return RoutedWorker()


def recover_world(engine, state, image):
    sling = state.slingshot

    if (
        sling is None
        or sling.reused
        or sling.score < 0.80
        or state.flying_birds
        or engine.entity_engine is None
    ):
        return state

    try:
        learned = predict_consensus(get_worker().predict, image)

        hybrid = evaluate_frame(
            engine,
            image,
            learned,
        )

        if hybrid is None:
            return state

        visible = [
            entity for entity in learned["entities"] if entity not in hybrid["buried"]
        ]

        entities = route_species(
            discard_colourless_blues(image, visible, sling),
            hybrid["hybrid"],
        )

        entities = recover_damaged_pigs(
            image,
            learned["entities"],
            entities,
        )

        if not state.pigs and all(entity["kind"] != "pig" for entity in entities):
            turned = find_turned_pigs(get_worker().predict, image, sling.bbox)
            entities = [*entities, *turned]

            print(f"Turned pig recovery: {len(turned)}")

        baseline = discard_loaded_fragment(state, entities)

        if state.loaded_bird is None:
            recovered = recover_loaded_roi(
                image,
                state.slingshot,
                entities,
                get_worker().predict,
            )

            if recovered is not None:
                entities = [*entities, recovered]

                print(
                    "Loaded ROI recovery: "
                    f"{recovered['kind']} "
                    f"score={recovered['score']:.3f} "
                    f"bbox={recovered['bbox']}"
                )

        routed = apply_routed_observations(
            baseline,
            entities,
            settled=True,
            standard_rules=True,
        )

        selected = select_recovery(
            baseline,
            routed,
        )

        if selected is baseline:
            selected = state

        print(
            "Routed recovery: "
            f"birds={state.bird_count}->{routed.bird_count} "
            f"pigs={state.pig_count}->{routed.pig_count} "
            f"merged_birds={selected.bird_count} "
            f"merged_pigs={selected.pig_count} "
            f"accepted={selected is not state}"
        )

        return selected

    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Routed recovery unavailable: {error}")

        return state
