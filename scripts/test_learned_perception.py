import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_iou

from yeet.ml.center_detector import CenterDetector
from yeet.ml.detection_data import CLASSES
from yeet.ml.tiled_detector import detect_image

COLORS = (
    "#ef4444",
    "#eab308",
    "#38bdf8",
    "#64748b",
    "#e2e8f0",
    "#84cc16",
    "#dc2626",
    "#f97316",
    "#ec4899",
    "#22c55e",
)


def select_recordings(root, limit):
    groups = {}

    for path in sorted(root.rglob("before.png")):
        group = path.relative_to(root).parts[0]

        groups.setdefault(group, []).append(path)

    ordered = sorted(
        groups,
        key=lambda name: (
            not name.startswith("day09"),
            name,
        ),
    )

    selected = []

    for name in ordered:
        if len(selected) >= limit:
            break

        selected.append(groups[name][0])

    if not selected:
        raise ValueError("No gameplay recordings found")

    return selected


def serialize_predictions(result):
    entities = []

    for box, score, label in zip(
        result["boxes"].cpu().tolist(),
        result["scores"].cpu().tolist(),
        result["labels"].cpu().tolist(),
        strict=True,
    ):
        x0, y0, x1, y1 = box

        entities.append(
            {
                "kind": CLASSES[label],
                "class_id": label,
                "score": score,
                "bbox": [
                    x0,
                    y0,
                    x1 - x0,
                    y1 - y0,
                ],
            }
        )

    return entities


def create_overlay(image, entities):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)

    for entity in entities:
        x, y, w, h = entity["bbox"]

        color = COLORS[entity["class_id"]]

        draw.rectangle(
            (x, y, x + w, y + h),
            outline=color,
            width=2,
        )

        label = (
            f"{entity['kind']} "
            f"{entity['score']:.2f}"
        )

        tx = int(x)
        ty = max(0, int(y) - 14)

        bounds = draw.textbbox(
            (tx, ty),
            label,
        )

        draw.rectangle(
            bounds,
            fill="#111827",
        )

        draw.text(
            (tx, ty),
            label,
            fill=color,
        )

    return canvas


def load_teacher():
    path = Path(
        "data/detection/pseudo/teacher_v1/manifest.jsonl"
    )

    if not path.exists():
        return {}

    records = {}

    for line in path.read_text().splitlines():
        if not line.strip():
            continue

        record = json.loads(line)

        records[str(Path(record["source"]).resolve())] = record

    return records


def xyxy(entity):
    x, y, w, h = entity["bbox"]

    return [x, y, x + w, y + h]


def compare_teacher(entities, record):
    if record is None:
        return None

    teacher = [
        entity
        for entity in record["confirmed"]
        if entity["kind"] in CLASSES
    ]

    matched = set()
    agreements = 0

    for learned in entities:
        candidates = [
            (index, entity)
            for index, entity in enumerate(teacher)
            if index not in matched
            and entity["kind"] == learned["kind"]
        ]

        if not candidates:
            continue

        overlaps = box_iou(
            torch.tensor(
                [xyxy(learned)],
                dtype=torch.float32,
            ),
            torch.tensor(
                [
                    xyxy(entity)
                    for _, entity in candidates
                ],
                dtype=torch.float32,
            ),
        )[0]

        best = int(overlaps.argmax())

        if overlaps[best].item() >= 0.50:
            matched.add(candidates[best][0])
            agreements += 1

    return {
        "teacher_entities": len(teacher),
        "learned_entities": len(entities),
        "agreements": agreements,
        "teacher_only": len(teacher) - agreements,
        "learned_only": len(entities) - agreements,
    }


def run(args):
    torch.set_num_threads(4)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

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

    paths = (
        args.images
        if args.images
        else select_recordings(
            Path("data/gameplay"),
            args.limit,
        )
    )

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output not empty: {args.output}")

    args.output.mkdir(parents=True, exist_ok=True)

    overlays = args.output / "overlays"
    overlays.mkdir()

    teacher = load_teacher()

    records = []
    totals = Counter()
    agreement_totals = Counter()
    compared = 0
    latencies = []

    print("========== LEARNED PERCEPTION ==========")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Threshold: {args.threshold}")
    print(f"Images: {len(paths)}")

    for index, path in enumerate(paths, start=1):
        with Image.open(path) as source:
            image = source.convert("RGB")

        if device.type == "cuda":
            torch.cuda.synchronize()

        started = perf_counter()

        result = detect_image(
            model,
            image,
            device,
            overlap=args.overlap,
            threshold=args.threshold,
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        latency = (perf_counter() - started) * 1000

        entities = serialize_predictions(result)

        counts = Counter(
            entity["kind"] for entity in entities
        )

        totals.update(counts)

        latencies.append(latency)

        comparison = compare_teacher(
            entities,
            teacher.get(str(path.resolve())),
        )

        if comparison is not None:
            agreement_totals.update(comparison)
            compared += 1

        overlay = create_overlay(image, entities)

        destination = overlays / f"{index:03d}.png"
        overlay.save(destination)

        records.append(
            {
                "source": str(path.resolve()),
                "width": image.width,
                "height": image.height,
                "tile_count": result["tile_count"],
                "latency_ms": latency,
                "entities": entities,
                "teacher_comparison": comparison,
                "overlay": str(destination),
            }
        )

        print(
            f"[{index:02d}] "
            f"{image.width}x{image.height} "
            f"tiles={result['tile_count']} "
            f"entities={len(entities)} "
            f"latency={latency:.2f} ms "
            f"classes={dict(counts)}"
        )

    (args.output / "predictions.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )

    timing = torch.tensor(latencies)

    print("\n========== DETECTION SUMMARY ==========")

    for kind, count in totals.most_common():
        print(f"{kind:12s}: {count}")

    print("\n========== PERFORMANCE ==========")
    print(f"Images: {len(records)}")
    print(f"Median: {timing.quantile(0.50).item():.3f} ms")
    print(f"P95: {timing.quantile(0.95).item():.3f} ms")
    print(f"Mean: {timing.mean().item():.3f} ms")

    print("\n========== TEACHER AGREEMENT ==========")
    print(f"Compared frames: {compared}")

    for key, value in agreement_totals.items():
        print(f"{key}: {value}")

    print(f"\nOutput: {args.output}")
    print("Independent real-image accuracy: NOT VERIFIED")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "models/center_detector/day10_full_v1/best.pt"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/detection/inference/full_v1"
        ),
    )

    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
    )

    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--overlap", type=int, default=96)

    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("Limit must be positive")

    if not 0 < args.threshold <= 1:
        parser.error("Invalid confidence threshold")

    if not 0 <= args.overlap < 384:
        parser.error("Invalid overlap")

    run(args)


if __name__ == "__main__":
    main()
