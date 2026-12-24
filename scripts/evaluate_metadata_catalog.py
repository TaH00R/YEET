import argparse
import json
from pathlib import Path

from yeet.vision.detectors.metadata_catalog import (
    MetadataCatalog,
    reconcile_level,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--census",
        type=Path,
        default=Path("data/metadata/level_census_v1.json"),
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("data/detection/routed/v1/predictions.json"),
    )

    parser.add_argument("--episode", default=None)

    parser.add_argument(
        "--verified-map",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detection/metadata/catalog_v1.json"),
    )

    args = parser.parse_args()

    catalog = MetadataCatalog.load(args.census)

    predictions = json.loads(args.predictions.read_text())

    verified = (
        json.loads(args.verified_map.read_text())
        if args.verified_map is not None
        else {}
    )

    print("========== METADATA CATALOG ==========")
    print(f"Registered levels: {len(catalog.levels)}")

    results = []

    for row in predictions:
        source = Path(row["source"])
        scene = source.parent.name
        entities = row["entities"]

        ranked = catalog.rank(
            entities,
            episode=args.episode,
        )

        print(f"\n========== {scene} ==========")

        if not ranked:
            raise ValueError("No candidate levels")

        best_distance = ranked[0][0]

        tied = [
            inventory for distance, inventory in ranked if distance == best_distance
        ]

        candidates = []

        for distance, inventory in ranked[:5]:
            candidate = {
                "episode": inventory.episode,
                "level": inventory.level,
                "distance": distance,
                "birds": inventory.birds,
                "pigs": inventory.pigs,
                "abilities": inventory.abilities,
                "recognized_inventory": (inventory.recognized_inventory),
            }

            candidates.append(candidate)

            print(
                f"{inventory.episode}/{inventory.level:15s} "
                f"distance={distance} "
                f"birds={inventory.birds} "
                f"pigs={inventory.pigs}"
            )

        audit = None

        if scene in verified:
            episode, level = verified[scene]

            inventory = catalog.get(episode, level)

            audit = reconcile_level(
                entities,
                inventory,
                identity_verified=True,
                initial_frame=True,
            )

            print("Identity: EXTERNALLY VERIFIED")
            print(f"Metadata active: {audit['metadata_active']}")
            print(f"Quarantined: {len(audit['quarantined'])}")
            print(f"Missing birds: {audit['missing_birds']}")
            print(f"Missing pigs: {audit['missing_pigs']}")

        else:
            print("Identity: UNVERIFIED")
            print(f"Tied best candidates: {len(tied)}")
            print("Metadata filtering: DISABLED")

        results.append(
            {
                "source": str(source),
                "identity_verified": scene in verified,
                "best_distance": best_distance,
                "tied_best_candidates": len(tied),
                "candidates": candidates,
                "reconciliation": audit,
            }
        )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(json.dumps(results, indent=2) + "\n")

    print("\n========== COMPLETE ==========")
    print(f"Frames: {len(results)}")
    print(f"Output: {args.output}")
    print("Execution policy: SHADOW ONLY")


if __name__ == "__main__":
    main()
