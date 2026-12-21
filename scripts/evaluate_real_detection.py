import argparse
import json
from collections import Counter
from pathlib import Path

from adapt_center_detector import (
    CLASSES,
    VALIDATION_SCENE,
    reference_annotations,
)


def iou(first, second):
    x, y, w, h = first
    a, b, c, d = second

    width = max(0, min(x + w, a + c) - max(x, a))
    height = max(0, min(y + h, b + d) - max(y, b))

    intersection = width * height
    union = w * h + c * d - intersection

    return intersection / union if union > 0 else 0.0


def read_rows(path):
    payload = json.loads(path.read_text())

    if isinstance(payload, list):
        return payload

    for key in ("frames", "predictions", "results"):
        if isinstance(payload.get(key), list):
            return payload[key]

    raise ValueError(f"Invalid prediction format: {path}")


def evaluate_frame(predictions, annotations, threshold):
    candidates = []

    for prediction_index, prediction in enumerate(predictions):
        for target_index, annotation in enumerate(annotations):
            class_id, *bbox = annotation

            if prediction["kind"] != CLASSES[class_id]:
                continue

            overlap = iou(prediction["bbox"], bbox)

            if overlap >= threshold:
                candidates.append((overlap, prediction_index, target_index))

    matched_predictions = set()
    matched_targets = set()
    overlaps = []

    for overlap, prediction_index, target_index in sorted(
        candidates,
        reverse=True,
    ):
        if prediction_index in matched_predictions or target_index in matched_targets:
            continue

        matched_predictions.add(prediction_index)
        matched_targets.add(target_index)
        overlaps.append(overlap)

    return {
        "tp": len(matched_targets),
        "fp": len(predictions) - len(matched_predictions),
        "fn": len(annotations) - len(matched_targets),
        "iou_sum": sum(overlaps),
    }


def summarize(metrics):
    tp = metrics["tp"]
    fp = metrics["fp"]
    fn = metrics["fn"]

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": metrics["iou_sum"] / tp if tp else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate(rows, reference, field, threshold):
    training = Counter()
    development = Counter()

    for row in rows:
        source = str(Path(row["source"]).resolve())
        index = reference[source]

        annotations = reference_annotations(index)
        predictions = row[field]

        metrics = evaluate_frame(
            predictions,
            annotations,
            threshold,
        )

        if index in VALIDATION_SCENE:
            development.update(metrics)
        else:
            training.update(metrics)

    return {
        "adaptation_replay": summarize(training),
        "reserved_development": summarize(development),
        "combined": summarize(training + development),
    }


def print_metrics(label, results):
    print(f"\n========== {label} ==========")

    for group, metrics in results.items():
        print(f"\n{group.upper()}")

        for name, value in metrics.items():
            if isinstance(value, float):
                print(f"  {name:12s}: {value:.4f}")
            else:
                print(f"  {name:12s}: {value}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--original",
        type=Path,
        default=Path("data/detection/inference/full_v1/predictions.json"),
    )

    parser.add_argument(
        "--adapted",
        type=Path,
        default=Path("data/detection/inference/adapted_v1/predictions.json"),
    )

    parser.add_argument(
        "--hybrid",
        type=Path,
        default=Path("data/detection/hybrid/adapted_v1/results.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detection/evaluation/real_development.json"),
    )

    args = parser.parse_args()

    original = read_rows(args.original)
    adapted = read_rows(args.adapted)

    if len(original) != 20:
        raise ValueError("Expected the original 20-frame dataset")

    reference = {
        str(Path(row["source"]).resolve()): index
        for index, row in enumerate(original, 1)
    }

    experiments = [
        ("original", original, "entities"),
        ("adapted", adapted, "entities"),
    ]

    if args.hybrid.exists():
        hybrid = read_rows(args.hybrid)

        experiments.extend(
            [
                ("classical", hybrid, "classical"),
                ("hybrid", hybrid, "hybrid"),
            ]
        )

    report = {}

    for threshold in (0.30, 0.50):
        print(f"\n========== IOU {threshold:.2f} ==========")
        report[str(threshold)] = {}

        for name, rows, field in experiments:
            sources = {str(Path(row["source"]).resolve()) for row in rows}

            if sources != set(reference) or len(rows) != len(reference):
                raise ValueError(f"Frame coverage mismatch: {name}")

            results = evaluate(
                rows,
                reference,
                field,
                threshold,
            )

            print_metrics(name.upper(), results)

            report[str(threshold)][name] = results

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(json.dumps(report, indent=2))

    print("\n========== EVALUATION COMPLETE ==========")
    print("Reference quality: VISUALLY ESTIMATED")
    print("Independent test: NO")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
