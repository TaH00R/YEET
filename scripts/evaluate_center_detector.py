import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from yeet.ml.center_detector import CenterDetector
from yeet.ml.detection_data import CLASSES, DetectionDataset
from yeet.ml.detection_decoder import decode_detections


def read_ground_truth(root, path):
    labels = root / "labels" / "train" / f"{path.stem}.txt"

    entities = []

    for line in labels.read_text().splitlines():
        if not line.strip():
            continue

        class_id, cx, cy, w, h = line.split()

        cx, cy, w, h = (float(value) * 384 for value in (cx, cy, w, h))

        entities.append(
            (
                int(class_id),
                [
                    cx - w / 2,
                    cy - h / 2,
                    cx + w / 2,
                    cy + h / 2,
                ],
            )
        )

    return entities


def box_iou(box, targets):
    intersection_min = np.maximum(
        box[:2],
        targets[:, :2],
    )

    intersection_max = np.minimum(
        box[2:],
        targets[:, 2:],
    )

    intersection = np.maximum(
        intersection_max - intersection_min,
        0,
    ).prod(axis=1)

    box_area = np.maximum(box[2:] - box[:2], 0).prod()

    target_areas = np.maximum(
        targets[:, 2:] - targets[:, :2],
        0,
    ).prod(axis=1)

    union = box_area + target_areas - intersection

    return intersection / np.maximum(union, 1e-9)


def evaluate_class(predictions, ground_truth, class_id, iou_threshold):
    targets = {}

    for image_index, entities in enumerate(ground_truth):
        boxes = [box for label, box in entities if label == class_id]

        targets[image_index] = np.asarray(
            boxes,
            dtype=np.float32,
        ).reshape(-1, 4)

    total = sum(len(boxes) for boxes in targets.values())

    matched = {
        index: np.zeros(len(boxes), dtype=bool) for index, boxes in targets.items()
    }

    candidates = []

    for image_index, prediction in enumerate(predictions):
        selected = prediction["labels"] == class_id

        for score, box in zip(
            prediction["scores"][selected],
            prediction["boxes"][selected],
            strict=True,
        ):
            candidates.append((float(score), image_index, box))

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    scores = []
    true_positives = []

    for score, image_index, box in candidates:
        scores.append(score)

        boxes = targets[image_index]

        if not len(boxes):
            true_positives.append(0)
            continue

        overlaps = box_iou(box, boxes)
        overlaps[matched[image_index]] = -1

        best = int(np.argmax(overlaps))

        if overlaps[best] >= iou_threshold:
            matched[image_index][best] = True
            true_positives.append(1)

        else:
            true_positives.append(0)

    scores = np.asarray(scores)
    true_positives = np.asarray(true_positives)

    cumulative_tp = np.cumsum(true_positives)
    cumulative_fp = np.cumsum(1 - true_positives)

    precision = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp,
        1,
    )

    recall = cumulative_tp / max(total, 1)

    ap = np.mean(
        [
            precision[recall >= threshold].max(initial=0)
            for threshold in np.linspace(0, 1, 101)
        ]
    )

    return {
        "ap": float(ap),
        "targets": total,
        "scores": scores,
        "true_positives": true_positives,
    }


def evaluate_predictions(predictions, ground_truth):
    thresholds = np.linspace(0.50, 0.95, 10)

    class_results = {}

    for class_id, kind in enumerate(CLASSES):
        evaluations = [
            evaluate_class(
                predictions,
                ground_truth,
                class_id,
                threshold,
            )
            for threshold in thresholds
        ]

        base = evaluations[0]

        if base["targets"] == 0:
            continue

        class_results[kind] = {
            "ap50": base["ap"],
            "ap75": evaluations[5]["ap"],
            "map": float(np.mean([result["ap"] for result in evaluations])),
            "targets": base["targets"],
            "scores": base["scores"],
            "true_positives": base["true_positives"],
        }

    if not class_results:
        raise ValueError("No evaluable classes")

    print("\n========== PER-CLASS EVALUATION ==========")

    for kind, result in class_results.items():
        print(
            f"{kind:12s} "
            f"targets={result['targets']:4d} "
            f"AP50={result['ap50']:.4f} "
            f"AP75={result['ap75']:.4f} "
            f"AP50-95={result['map']:.4f}"
        )

    print("\n========== AGGREGATE METRICS ==========")

    for metric in ("ap50", "ap75", "map"):
        value = np.mean([result[metric] for result in class_results.values()])

        print(f"{metric}: {value:.6f}")

    print("\n========== CONFIDENCE SWEEP ==========")

    total = sum(result["targets"] for result in class_results.values())

    for threshold in (0.05, 0.10, 0.20, 0.30, 0.50, 0.70):
        tp = 0
        fp = 0

        for result in class_results.values():
            selected = result["scores"] >= threshold

            matching = result["true_positives"][selected]

            tp += int(matching.sum())
            fp += len(matching) - int(matching.sum())

        fn = total - tp

        precision = tp / max(tp + fp, 1)
        recall = tp / max(total, 1)

        f1 = 2 * precision * recall / max(precision + recall, 1e-9)

        print(
            f"threshold={threshold:.2f} "
            f"precision={precision:.4f} "
            f"recall={recall:.4f} "
            f"f1={f1:.4f} "
            f"TP={tp} FP={fp} FN={fn}"
        )


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )

    if checkpoint["classes"] != list(CLASSES):
        raise ValueError("Checkpoint class mismatch")

    model = CenterDetector(
        classes=len(CLASSES),
        pretrained=False,
    ).to(device)

    model.load_state_dict(checkpoint["model"])
    model.eval()

    training = {path.stem for path in (args.train / "images" / "train").glob("*.jpg")}

    paths = [
        path
        for path in sorted((args.dataset / "images" / "train").glob("*.jpg"))
        if path.stem not in training
    ]

    if args.limit > 0:
        paths = paths[: args.limit]

    dataset = DetectionDataset(args.dataset, paths)

    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=2,
    )

    predictions = []
    ground_truth = [read_ground_truth(args.dataset, path) for path in paths]

    latency = 0.0

    print("========== DETECTOR EVALUATION ==========")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Epoch: {checkpoint['epoch']}")
    print(f"Device: {device}")
    print(f"Evaluation images: {len(dataset)}")

    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = perf_counter()

            logits, geometry = model(images)

            detections = decode_detections(
                logits,
                geometry,
                stride=checkpoint["stride"],
                threshold=0.01,
                topk=100,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()

            latency += perf_counter() - start

            for detection in detections:
                predictions.append(
                    {key: value.cpu().numpy() for key, value in detection.items()}
                )

    evaluate_predictions(predictions, ground_truth)

    print("\n========== INFERENCE PERFORMANCE ==========")
    print(f"Images: {len(dataset)}")
    print(f"Total inference time: {latency:.3f}s")
    print(f"Throughput: {len(dataset) / latency:.2f} images/s")
    print(f"Amortized latency: {latency * 1000 / len(dataset):.3f} ms/image")

    print("\nEvaluation domain: SYNTHETIC")
    print("Independent real-gameplay evaluation: NOT RUN")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/center_detector/day10_smoke/best.pt"),
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/detection/exports/pilot"),
    )

    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/detection/exports/train_v1"),
    )

    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()

    if args.batch <= 0:
        parser.error("Batch size must be positive")

    evaluate(args)


if __name__ == "__main__":
    main()
