import atexit
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
from evaluate_hybrid_proposals import evaluate_frame
from live_routed_shadow import infer, receive

from yeet.vision.detectors.species_router import route_species
from yeet.vision.routed_world import apply_routed_observations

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


def preserves_entities(baseline, candidates, *, birds=False):
    available = list(candidates)

    for entity in baseline:
        matches = [
            candidate
            for candidate in available
            if (not birds or candidate.species == entity.species)
            and entity.bbox.iou(candidate.bbox) >= 0.30
        ]

        if not matches:
            return False

        best = max(
            matches,
            key=lambda candidate: entity.bbox.iou(candidate.bbox),
        )

        available.remove(best)

    return True


def select_recovery(baseline, routed):
    if baseline.ready_to_plan:
        return baseline

    if not routed.ready_to_plan:
        return baseline

    if not preserves_entities(
        baseline.birds,
        routed.birds,
        birds=True,
    ):
        return baseline

    if not preserves_entities(
        baseline.pigs,
        routed.pigs,
    ):
        return baseline

    if baseline.loaded_bird is not None:
        loaded = routed.loaded_bird

        if loaded is None:
            return baseline

        if loaded.species != baseline.loaded_bird.species:
            return baseline

        if loaded.bbox.iou(baseline.loaded_bird.bbox) < 0.30:
            return baseline

    return routed


def recover_world(engine, state, image):
    if state.ready_to_plan:
        return state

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
        learned = get_worker().predict(image)

        hybrid = evaluate_frame(
            engine,
            image,
            learned,
        )

        if hybrid is None:
            return state

        entities = route_species(
            learned["entities"],
            hybrid["hybrid"],
        )

        routed = apply_routed_observations(
            state,
            entities,
            settled=True,
            standard_rules=True,
        )

        selected = select_recovery(
            state,
            routed,
        )

        print(
            "Routed recovery: "
            f"birds={state.bird_count}->{routed.bird_count} "
            f"pigs={state.pig_count}->{routed.pig_count} "
            f"accepted={selected is routed}"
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
