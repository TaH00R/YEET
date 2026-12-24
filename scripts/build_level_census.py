import argparse
import json
import struct
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path
from time import perf_counter

from audit_level_entities import StaticTableAnalyzer
from inspect_level_metadata import BytecodeReader, decode

BIRD_TYPES = {
    "RedBird": "red",
    "YellowBird": "yellow",
    "BlueBird": "blue",
    "SmallBlueBird": "blue",
    "BlackBird": "black",
    "BlackBird_Shockwave": "black",
    "WhiteBird": "white",
    "BasicBird2": "white",
    "BoomerangBird": "green",
    "RedBigBird": "terence",
    "BigRedBird": "terence",
    "GlobeBird": "orange",
    "OrangeBird": "orange",
    "PinkBird": "pink",
}


def valid_number(value):
    return type(value) in (int, float) and isfinite(value)


def analyze_level(source):
    reader = BytecodeReader(decode(source))

    prototype = reader.prototype()

    metadata = StaticTableAnalyzer(prototype).analyze()

    world = metadata.get("world")

    if not isinstance(world, dict):
        raise TypeError("Missing world table")

    definitions = Counter()

    birds = Counter()
    pigs = Counter()
    abilities = Counter()
    unknown_birds = Counter()

    object_count = 0
    geometry_count = 0

    for record in world.values():
        if not isinstance(record, dict):
            continue

        definition = record.get("definition")

        if not isinstance(definition, str):
            continue

        object_count += 1

        definitions[definition] += 1

        if all(valid_number(record.get(field)) for field in ("x", "y", "angle")):
            geometry_count += 1

        if definition in BIRD_TYPES:
            birds[BIRD_TYPES[definition]] += 1

        elif definition.endswith("Piglette"):
            pigs[definition] += 1

        elif "Bird" in definition:
            unknown_birds[definition] += 1

        if definition == "BlackBird_Shockwave":
            abilities["shockwave"] += 1

    return {
        "episode": source.parent.name,
        "level": source.stem,
        "objects": object_count,
        "complete_geometry_records": geometry_count,
        "birds": dict(birds),
        "pigs": dict(pigs),
        "abilities": dict(abilities),
        "unknown_bird_definitions": dict(unknown_birds),
        "definitions": dict(definitions),
        "bird_camera": "birdCameraData" in metadata,
        "castle_camera": "castleCameraData" in metadata,
        "physics_scale": "physicsToWorld" in metadata,
    }


def safe_analyze(source):
    try:
        return analyze_level(source), None

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        struct.error,
        subprocess.CalledProcessError,
    ) as error:
        return None, {
            "episode": source.parent.name,
            "level": source.stem,
            "error": str(error),
        }


def build(args):
    root = args.game_dir / "data/levels"

    paths = sorted(
        path for path in root.rglob("*.lua") if not path.name.endswith(".scripts.lua")
    )

    if not paths:
        raise ValueError("No level candidates found")

    if args.workers <= 0:
        raise ValueError("Workers must be positive")

    print("========== YEET LEVEL CENSUS ==========")

    print(f"Candidate files: {len(paths)}")
    print(f"Workers: {args.workers}")

    started = perf_counter()

    records = []
    failures = []

    birds = Counter()
    pigs = Counter()
    definitions = Counter()
    abilities = Counter()
    episodes = Counter()
    unknown = Counter()

    total_objects = 0
    complete_geometry = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, (result, error) in enumerate(
            executor.map(safe_analyze, paths),
            1,
        ):
            if error is not None:
                failures.append(error)

            else:
                records.append(result)

                episodes[result["episode"]] += 1
                birds.update(result["birds"])
                pigs.update(result["pigs"])
                abilities.update(result["abilities"])
                definitions.update(result["definitions"])
                unknown.update(result["unknown_bird_definitions"])

                total_objects += result["objects"]

                complete_geometry += result["complete_geometry_records"]

            if index % 25 == 0 or index == len(paths):
                print(
                    f"[{index:04d}/{len(paths)}] "
                    f"parsed={len(records)} "
                    f"failed={len(failures)}",
                    flush=True,
                )

    elapsed = perf_counter() - started

    report = {
        "candidate_files": len(paths),
        "parsed": len(records),
        "failed": len(failures),
        "elapsed_seconds": elapsed,
        "objects": total_objects,
        "complete_geometry_records": complete_geometry,
        "episodes": dict(episodes),
        "birds": dict(birds),
        "pigs": dict(pigs),
        "abilities": dict(abilities),
        "unknown_bird_definitions": dict(unknown),
        "unique_definitions": len(definitions),
        "levels": records,
        "failures": failures,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(json.dumps(report, indent=2) + "\n")

    print("\n========== SUMMARY ==========")
    print(f"Candidate files: {len(paths)}")
    print(f"Parsed files: {len(records)}")
    print(f"Failed files: {len(failures)}")
    print(f"Total objects: {total_objects:,}")
    print(f"Complete geometry: {complete_geometry:,}")
    print(f"Unique definitions: {len(definitions)}")
    print(f"Elapsed: {elapsed:.3f} seconds")

    sections = {
        "EPISODES": episodes,
        "BIRD COVERAGE": birds,
        "PIG VARIANTS": pigs,
        "ABILITY VARIANTS": abilities,
        "UNKNOWN BIRD DEFINITIONS": unknown,
    }

    for name, values in sections.items():
        print(f"\n========== {name} ==========")

        for definition, count in values.most_common():
            print(f"{definition:35s}: {count}")

    print(f"\nOutput: {args.output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--game-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/metadata/level_census_v1.json"),
    )

    build(parser.parse_args())


if __name__ == "__main__":
    main()
