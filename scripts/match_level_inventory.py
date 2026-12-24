import json
from collections import Counter
from pathlib import Path

CENSUS = Path("data/metadata/level_census_v1.json")

ANNOTATIONS = Path("data/detection/real_v2/annotations")


def main():
    records = json.loads(CENSUS.read_text())["levels"]

    paths = sorted(ANNOTATIONS.glob("*.json"))

    if not paths:
        raise ValueError("No annotations found")

    print("========== LEVEL INVENTORY MATCHING ==========")

    for path in paths:
        data = json.loads(path.read_text())

        birds = Counter(
            entity["kind"] for entity in data["entities"] if entity["kind"] != "pig"
        )

        pigs = sum(entity["kind"] == "pig" for entity in data["entities"])

        source = Path(data["image"])

        matches = []

        for record in records:
            if record["episode"] != "pack1":
                continue

            candidate_birds = Counter(record["birds"])

            candidate_pigs = sum(record["pigs"].values())

            bird_difference = sum(
                abs(birds.get(kind, 0) - candidate_birds.get(kind, 0))
                for kind in (set(birds) | set(candidate_birds))
            )

            pig_difference = abs(pigs - candidate_pigs)

            distance = bird_difference + pig_difference

            matches.append(
                {
                    "level": record["level"],
                    "birds": dict(candidate_birds),
                    "pigs": candidate_pigs,
                    "distance": distance,
                }
            )

        matches.sort(
            key=lambda item: (
                item["distance"],
                item["level"],
            )
        )

        print(f"\n========== {source.parent.name} ==========")
        print(f"Observed birds: {dict(birds)}")
        print(f"Observed pigs: {pigs}")

        if not matches:
            print("No matching episode records")
            continue

        exact = [match for match in matches if match["distance"] == 0]

        print(f"Exact inventory matches: {len(exact)}")

        for match in matches[:5]:
            print(
                f"  {match['level']:15s} "
                f"birds={match['birds']} "
                f"pigs={match['pigs']} "
                f"distance={match['distance']}"
            )


if __name__ == "__main__":
    main()
