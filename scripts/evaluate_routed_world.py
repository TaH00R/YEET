import json
from pathlib import Path

import cv2

from yeet.planning.world_shadow import WorldShadow
from yeet.vision.production import create_production_perception
from yeet.vision.routed_world import apply_routed_observations
from yeet.world.state import WorldPhase


def main():
    source = Path("data/detection/routed/v1/predictions.json")

    records = json.loads(source.read_text())

    engine = create_production_perception(
        templates=Path("data/templates"),
        sprites=Path("data/assets/game_sprites"),
        refined=True,
        include_blocks=True,
    )

    results = []

    print("========== ROUTED WORLD INTEGRATION ==========")

    for index, row in enumerate(records, start=1):
        path = Path(row["source"])
        image = cv2.imread(str(path))

        if image is None:
            raise OSError(f"Unable to read {path}")

        baseline = engine.analyze(
            image,
            frame_id=index,
            timestamp=float(index),
            phase=WorldPhase.PLAYING,
        )

        routed = apply_routed_observations(
            baseline,
            row["entities"],
            initial_frame=True,
            settled=True,
        )

        loaded = routed.loaded_bird

        result = {
            "source": str(path),
            "baseline_birds": baseline.bird_count,
            "baseline_pigs": baseline.pig_count,
            "routed_birds": routed.bird_count,
            "routed_pigs": routed.pig_count,
            "blocks": routed.block_count,
            "loaded_species": (loaded.species.value if loaded is not None else None),
            "inventory_complete": (routed.birds_remaining is not None),
            "structural_readiness": routed.ready_to_plan,
            "persistent_world": None,
            "execution_authorized": False,
        }

        if routed.ready_to_plan:
            shadow = WorldShadow(
                path.parent.name,
                routed,
            )

            result["persistent_world"] = shadow.to_dict()

        results.append(result)

        print(f"\n========== {path.parent.name} ==========")
        print(f"Birds: {baseline.bird_count} -> {routed.bird_count}")
        print(f"Pigs: {baseline.pig_count} -> {routed.pig_count}")
        print(f"Blocks: {routed.block_count}")
        print(f"Loaded: {result['loaded_species']}")
        print(f"Structural readiness: {routed.ready_to_plan}")
        print(f"Persistent world initialized: {result['persistent_world'] is not None}")

    output = Path("data/detection/routed/world_v1")
    output.mkdir(parents=True, exist_ok=True)

    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    initialized = sum(row["persistent_world"] is not None for row in results)

    print("\n========== SUMMARY ==========")
    print(f"Frames: {len(results)}")
    print(f"Initialized worlds: {initialized}")
    print(f"Output: {output}")
    print("Execution policy: SHADOW ONLY")


if __name__ == "__main__":
    main()
