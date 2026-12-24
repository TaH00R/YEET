import json
from collections import Counter
from pathlib import Path

from evaluate_real_detection import (
    evaluate_frame,
    read_rows,
    summarize,
)

from yeet.ml.detection_data import CLASSES
from yeet.vision.detectors.species_router import route_species


def index_rows(path):
    rows = read_rows(Path(path))

    return {str(Path(row["source"]).resolve()): row for row in rows}


def load_references():
    references = {}

    directory = Path("data/detection/independent_v3/annotations")

    for path in sorted(directory.glob("*.json")):
        row = json.loads(path.read_text())

        source = str(Path(row["image"]).resolve())

        references[source] = [
            (CLASSES.index(entity["kind"]), *entity["bbox"])
            for entity in row["entities"]
        ]

    return references


def main():
    learned = index_rows("data/detection/inference/test_adapted_v2/predictions.json")

    hybrid = index_rows("data/detection/hybrid/test_v3/results.json")

    references = load_references()

    if not (set(learned) == set(hybrid) == set(references)):
        raise ValueError("Frame coverage mismatch")

    if not references:
        raise ValueError("No reference annotations")

    routed = []

    for source in sorted(references):
        entities = route_species(
            learned[source]["entities"],
            hybrid[source]["hybrid"],
        )

        routed.append(
            {
                "source": source,
                "entities": entities,
            }
        )

    report = {}

    for threshold in (0.30, 0.50):
        print(f"\n========== IOU {threshold:.2f} ==========")

        totals = Counter()
        per_class = {kind: Counter() for kind in CLASSES}

        for row in routed:
            source = row["source"]
            targets = references[source]
            predictions = row["entities"]

            metrics = evaluate_frame(
                predictions,
                targets,
                threshold,
            )

            totals.update(metrics)

            print(
                f"{Path(source).parent.name:20s} "
                f"TP={metrics['tp']:2d} "
                f"FP={metrics['fp']:2d} "
                f"FN={metrics['fn']:2d}"
            )

            for class_id, kind in enumerate(CLASSES):
                per_class[kind].update(
                    evaluate_frame(
                        [entity for entity in predictions if entity["kind"] == kind],
                        [target for target in targets if target[0] == class_id],
                        threshold,
                    )
                )

        overall = summarize(totals)

        print("\n========== OVERALL ==========")

        for key, value in overall.items():
            print(f"{key:15s}: {value:.4f}")

        print("\n========== PER CLASS ==========")

        class_results = {}

        for kind, metrics in per_class.items():
            if not sum(metrics[key] for key in ("tp", "fp", "fn")):
                continue

            result = summarize(metrics)
            class_results[kind] = result

            print(
                f"{kind:12s} "
                f"P={result['precision']:.4f} "
                f"R={result['recall']:.4f} "
                f"F1={result['f1']:.4f}"
            )

        report[str(threshold)] = {
            "overall": overall,
            "classes": class_results,
        }

    output = Path("data/detection/routed/v1")
    output.mkdir(parents=True, exist_ok=True)

    (output / "predictions.json").write_text(json.dumps(routed, indent=2) + "\n")

    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")

    print("\n========== COMPLETE ==========")
    print(f"Output: {output}")
    print("Execution policy: SHADOW ONLY")
    print("Fresh independent evaluation: PENDING")


if __name__ == "__main__":
    main()
