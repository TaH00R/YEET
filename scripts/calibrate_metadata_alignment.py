import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_level_entities import StaticTableAnalyzer
from build_level_census import BIRD_TYPES
from inspect_level_metadata import BytecodeReader, decode

CENSUS = Path("data/metadata/level_census_v1.json")

ANNOTATIONS = Path("data/detection/real_v2/annotations")


def center(bbox):
    x, y, w, h = bbox

    return x + w / 2, y + h / 2


def fit_transform(world, screen, vertical_sign):
    world = np.asarray(world, dtype=np.float64)
    screen = np.asarray(screen, dtype=np.float64)

    if len(world) != len(screen) or len(world) < 2:
        return None

    adjusted = world * np.array(
        [
            1.0,
            vertical_sign,
        ]
    )

    mean_world = adjusted.mean(axis=0)
    mean_screen = screen.mean(axis=0)

    centered_world = adjusted - mean_world
    centered_screen = screen - mean_screen

    denominator = np.sum(centered_world**2)

    if denominator <= 1e-9:
        return None

    scale = float(np.sum(centered_world * centered_screen) / denominator)

    if scale <= 0 or not np.isfinite(scale):
        return None

    translation = mean_screen - scale * mean_world

    projected = adjusted * scale + translation

    errors = np.linalg.norm(
        projected - screen,
        axis=1,
    )

    return {
        "scale": scale,
        "vertical_sign": vertical_sign,
        "translation": translation,
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "max_error": float(errors.max()),
    }


def best_transform(world, screen):
    candidates = [
        result
        for sign in (1, -1)
        if (
            result := fit_transform(
                world,
                screen,
                sign,
            )
        )
        is not None
    ]

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda result: result["rmse"],
    )


def project(point, transform):
    adjusted = np.asarray(point) * np.array(
        [
            1,
            transform["vertical_sign"],
        ]
    )

    return adjusted * transform["scale"] + transform["translation"]


def bird_alignment(world_birds, observed, transform):
    candidates = []

    for index, (species, point) in enumerate(world_birds):
        projected = project(point, transform)

        for target_index, entity in enumerate(observed):
            if entity["kind"] != species:
                continue

            target = np.asarray(center(entity["bbox"]))

            error = float(np.linalg.norm(projected - target))

            candidates.append((error, index, target_index))

    used_world = set()
    used_observed = set()
    errors = []

    for error, index, target_index in sorted(candidates):
        if index in used_world:
            continue

        if target_index in used_observed:
            continue

        used_world.add(index)
        used_observed.add(target_index)

        errors.append(error)

    if not errors:
        return None

    return {
        "matched": len(errors),
        "mean_error": float(np.mean(errors)),
        "max_error": float(np.max(errors)),
    }


def load_reference(source):
    prototype = BytecodeReader(decode(source)).prototype()

    metadata = StaticTableAnalyzer(prototype).analyze()

    pigs = []
    birds = []

    for record in metadata["world"].values():
        if not isinstance(record, dict):
            continue

        definition = record.get("definition")

        if not isinstance(definition, str):
            continue

        if "x" not in record or "y" not in record:
            continue

        point = (
            float(record["x"]),
            float(record["y"]),
        )

        if definition.endswith("Piglette"):
            pigs.append(point)

        elif definition in BIRD_TYPES:
            birds.append((BIRD_TYPES[definition], point))

    pigs.sort(key=lambda point: point[0])

    return pigs, birds


def run(args):
    census = json.loads(CENSUS.read_text())["levels"]

    levels = [record for record in census if record["episode"] == args.episode]

    if not levels:
        raise ValueError("No matching episode records")

    print("========== METADATA ALIGNMENT ==========")

    for path in sorted(ANNOTATIONS.glob("*.json")):
        annotation = json.loads(path.read_text())

        entities = annotation["entities"]

        birds = Counter(
            entity["kind"] for entity in entities if entity["kind"] != "pig"
        )

        pigs = sorted(
            [center(entity["bbox"]) for entity in entities if entity["kind"] == "pig"],
            key=lambda point: point[0],
        )

        candidates = [
            record
            for record in levels
            if Counter(record["birds"]) == birds
            and sum(record["pigs"].values()) == len(pigs)
        ]

        scene = Path(annotation["image"]).parent.name

        print(f"\n========== {scene} ==========")

        if len(pigs) < 2:
            print("Insufficient pig references")
            continue

        if not candidates:
            print("No exact inventory matches")
            continue

        results = []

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
                pigs,
            )

            if transform is None:
                continue

            bird_result = bird_alignment(
                world_birds,
                [entity for entity in entities if entity["kind"] != "pig"],
                transform,
            )

            results.append(
                (
                    candidate["level"],
                    transform,
                    bird_result,
                )
            )

        results.sort(key=lambda item: item[1]["rmse"])

        for level, transform, bird_result in results:
            print(f"\nCandidate: {level}")
            print(f"Scale: {transform['scale']:.6f}")
            print(f"Vertical sign: {transform['vertical_sign']}")
            print(f"Pig RMSE: {transform['rmse']:.3f} px")
            print(f"Pig max error: {transform['max_error']:.3f} px")

            if bird_result is not None:
                print(f"Bird matches: {bird_result['matched']}")

                print(f"Bird mean error: {bird_result['mean_error']:.3f} px")

                print(f"Bird max error: {bird_result['max_error']:.3f} px")

        if results:
            print(f"\nBest fitted candidate: {results[0][0]}")

    print("\n========== COMPLETE ==========")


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

    run(parser.parse_args())


if __name__ == "__main__":
    main()
