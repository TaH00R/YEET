import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from calibrate_metadata_alignment import (
    best_transform,
    center,
    load_reference,
    project,
)
from scipy.optimize import linear_sum_assignment

CENSUS = Path("data/metadata/level_census_v1.json")

ANNOTATIONS = Path("data/detection/real_v2/annotations")


def match_queue(world_birds, observed, transform):
    remaining = set(range(len(world_birds)))

    errors = []

    species_list = {species for species, _ in world_birds}

    for species in sorted(species_list):
        world_indices = [
            index for index, (kind, _) in enumerate(world_birds) if kind == species
        ]

        targets = [
            center(entity["bbox"])
            for entity in observed
            if entity["kind"] == species and not entity.get("loaded", False)
        ]

        if not targets or not world_indices:
            continue

        projected = np.asarray(
            [project(world_birds[index][1], transform) for index in world_indices]
        )

        targets = np.asarray(
            targets,
            dtype=np.float64,
        )

        distances = np.linalg.norm(
            projected[:, None, :] - targets[None, :, :],
            axis=2,
        )

        rows, columns = linear_sum_assignment(distances)

        for row, column in zip(rows, columns, strict=True):
            remaining.discard(world_indices[row])

            errors.append(float(distances[row, column]))

    return {
        "matched_queue_birds": len(errors),
        "mean_queue_error": (float(np.mean(errors)) if errors else 0.0),
        "max_queue_error": max(errors, default=0.0),
        "remaining_species": [world_birds[index][0] for index in sorted(remaining)],
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--game-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--episode",
        default="pack1",
    )

    args = parser.parse_args()

    census = json.loads(CENSUS.read_text())["levels"]

    print("========== QUEUE PROJECTION ==========")

    for path in sorted(ANNOTATIONS.glob("*.json")):
        annotation = json.loads(path.read_text())

        entities = annotation["entities"]

        observed_birds = [entity for entity in entities if entity["kind"] != "pig"]

        inventory = Counter(entity["kind"] for entity in observed_birds)

        observed_pigs = sorted(
            [center(entity["bbox"]) for entity in entities if entity["kind"] == "pig"],
            key=lambda point: point[0],
        )

        observed_loaded = [
            entity["kind"] for entity in observed_birds if entity.get("loaded", False)
        ]

        candidates = [
            record
            for record in census
            if record["episode"] == args.episode
            and Counter(record["birds"]) == inventory
            and sum(record["pigs"].values()) == len(observed_pigs)
        ]

        solutions = []

        for candidate in candidates:
            source = (
                args.game_dir
                / "data/levels"
                / candidate["episode"]
                / f"{candidate['level']}.lua"
            )

            world_pigs, world_birds = load_reference(source)

            transform = best_transform(
                world_pigs,
                observed_pigs,
            )

            if transform is None:
                continue

            result = match_queue(
                world_birds,
                observed_birds,
                transform,
            )

            solutions.append(
                (
                    transform["rmse"],
                    candidate["level"],
                    result,
                )
            )

        scene = Path(annotation["image"]).parent.name

        print(f"\n========== {scene} ==========")

        if not solutions:
            print("No valid alignment")
            continue

        solutions.sort(key=lambda item: item[0])

        rmse, level, result = solutions[0]

        print(f"Internal level: {level}")
        print(f"Pig RMSE: {rmse:.3f} px")

        print(f"Matched queue birds: {result['matched_queue_birds']}")

        print(f"Mean queue error: {result['mean_queue_error']:.3f} px")

        print(f"Max queue error: {result['max_queue_error']:.3f} px")

        print(
            "Remaining metadata species:",
            result["remaining_species"],
        )

        print(
            "Observed loaded species:",
            observed_loaded,
        )

        print(
            "Loaded species agreement:",
            Counter(result["remaining_species"]) == Counter(observed_loaded),
        )


if __name__ == "__main__":
    main()
