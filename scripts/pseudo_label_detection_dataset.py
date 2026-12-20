import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from detection_dataset import image_identity, load_manifest
from PIL import Image

from yeet.vision.detectors.entity_verification import bbox_iou
from yeet.vision.production import create_production_perception


def serialize_entity(entity):
    return {
        "kind": entity.kind,
        "bbox": [int(value) for value in entity.bbox],
        "score": float(entity.score),
        "margin": float(entity.margin),
        "context": entity.context,
        "loaded": entity.context == "loaded",
    }


def confident(entity):
    threshold = 0.78 if entity.context == "loaded" else 0.82

    return entity.score >= threshold and entity.margin >= 0.04


def match_entities(first, second):
    confirmed = []
    uncertain = []
    used = set()

    ordered = sorted(
        first,
        key=lambda entity: entity.score,
        reverse=True,
    )

    for entity in ordered:
        candidates = [
            (index, bbox_iou(entity.bbox, alternative.bbox))
            for index, alternative in enumerate(second)
            if index not in used
            and entity.kind == alternative.kind
            and entity.context == alternative.context
        ]

        payload = serialize_entity(entity)

        if not candidates:
            payload["reason"] = "missing_correspondence"
            uncertain.append(payload)
            continue

        index, overlap = max(
            candidates,
            key=lambda candidate: candidate[1],
        )

        alternative = second[index]

        if overlap < 0.60:
            payload["reason"] = "spatial_disagreement"
            uncertain.append(payload)
            continue

        used.add(index)

        payload["agreement_iou"] = float(overlap)
        payload["secondary_score"] = float(alternative.score)
        payload["secondary_margin"] = float(alternative.margin)

        if not confident(entity) or not confident(alternative):
            payload["reason"] = "insufficient_confidence"
            uncertain.append(payload)
            continue

        confirmed.append(payload)

    for index, entity in enumerate(second):
        if index not in used:
            payload = serialize_entity(entity)
            payload["reason"] = "secondary_only"
            uncertain.append(payload)

    return confirmed, uncertain


def serialize_rejections(result):
    rejections = []

    for rejected in result.verification.rejected:
        rejections.append(
            {
                "kind": rejected.candidate.kind,
                "bbox": [int(value) for value in rejected.candidate.bbox],
                "reason": str(rejected.reason),
                "best_kind": rejected.best_kind,
                "best_score": (
                    float(rejected.best_score)
                    if rejected.best_score is not None
                    else None
                ),
                "margin": float(rejected.margin),
            }
        )

    return rejections


def analyze_frame(engine, image):
    sling = engine.slingshot_detector.detect(image)

    altered = np.clip(
        image.astype(np.float32) * 0.97 + 4,
        0,
        255,
    ).astype(np.uint8)

    alternative_sling = engine.slingshot_detector.detect(altered)

    if sling is None or alternative_sling is None:
        return {
            "confirmed": [],
            "uncertain": [],
            "rejected": [],
            "status": "slingshot_unresolved",
        }

    first = engine.entity_engine.analyze(image, sling)

    second = engine.entity_engine.analyze(
        altered,
        alternative_sling,
    )

    confirmed, uncertain = match_entities(
        first.verification.entities,
        second.verification.entities,
    )

    sling_overlap = bbox_iou(
        sling.bbox,
        alternative_sling.bbox,
    )

    sling_payload = {
        "kind": "slingshot",
        "bbox": [int(value) for value in sling.bbox],
        "score": float(sling.score),
        "secondary_score": float(alternative_sling.score),
        "agreement_iou": float(sling_overlap),
        "loaded": False,
    }

    if min(sling.score, alternative_sling.score) >= 0.80 and sling_overlap >= 0.80:
        confirmed.append(sling_payload)

    else:
        sling_payload["reason"] = "slingshot_disagreement"
        uncertain.append(sling_payload)

    return {
        "confirmed": confirmed,
        "uncertain": uncertain,
        "rejected": serialize_rejections(first),
        "status": "processed",
    }


def process_recordings(args):
    real_root = Path("data/detection/real")
    manifest = load_manifest(real_root)

    registered = manifest["samples"]

    paths = sorted(args.gameplay.rglob("before.png"))

    if not paths:
        raise RuntimeError("No recorded gameplay frames found")

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output not empty: {args.output}")

    args.output.mkdir(parents=True, exist_ok=True)

    engine = create_production_perception(
        templates=Path("data/templates"),
        sprites=Path("data/assets/game_sprites"),
        refined=True,
        include_blocks=False,
    )

    seen = set()
    classes = Counter()
    statuses = Counter()

    processed = 0
    duplicate_count = 0
    held_out_skipped = 0
    uncertain_count = 0
    rejected_count = 0

    latencies = []

    start = perf_counter()

    destination = args.output / "manifest.jsonl"

    with destination.open("w") as stream:
        for path in paths:
            if processed >= args.limit:
                break

            with Image.open(path) as source:
                identity = image_identity(source.convert("RGB"))

            if identity in seen:
                duplicate_count += 1
                continue

            seen.add(identity)

            sample = registered.get(identity)

            if sample and sample["split"] != "train":
                held_out_skipped += 1
                continue

            image = cv2.imread(str(path))

            if image is None:
                raise OSError(f"Unable to read {path}")

            height, width = image.shape[:2]

            frame_start = perf_counter()

            result = analyze_frame(engine, image)

            latency = (perf_counter() - frame_start) * 1000
            latencies.append(latency)

            confirmed = result["confirmed"]
            uncertain = result["uncertain"]
            rejected = result["rejected"]

            split = sample["split"] if sample else "unassigned"

            level = sample["level"] if sample else None

            payload = {
                "identity": identity,
                "source": str(path.resolve()),
                "width": width,
                "height": height,
                "level": level,
                "split": split,
                "annotation_source": "classical_teacher",
                "complete": False,
                "latency_ms": latency,
                **result,
            }

            stream.write(json.dumps(payload) + "\n")
            stream.flush()

            processed += 1

            statuses[result["status"]] += 1

            classes.update(entity["kind"] for entity in confirmed)

            uncertain_count += len(uncertain)
            rejected_count += len(rejected)

            print(
                f"[{processed:03d}] "
                f"stable={len(confirmed):2d} "
                f"uncertain={len(uncertain):2d} "
                f"rejected={len(rejected):2d} "
                f"split={split:10s} "
                f"latency={latency:.2f} ms"
            )

    elapsed = perf_counter() - start

    report = {
        "processed": processed,
        "duplicates": duplicate_count,
        "held_out_skipped": held_out_skipped,
        "confirmed": sum(classes.values()),
        "uncertain": uncertain_count,
        "rejected": rejected_count,
        "classes": dict(classes),
        "statuses": dict(statuses),
        "elapsed_seconds": elapsed,
    }

    if latencies:
        report["median_ms"] = float(np.median(latencies))
        report["p95_ms"] = float(np.percentile(latencies, 95))

    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    print("\n========== PSEUDO-LABEL SUMMARY ==========")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\n========== CLASS COVERAGE ==========")

    for kind, count in sorted(classes.items()):
        print(f"{kind:12s}: {count}")

    print(f"\nOutput: {destination}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gameplay",
        type=Path,
        default=Path("data/gameplay"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detection/pseudo/teacher_v1"),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=160,
    )

    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("Limit must be positive")

    process_recordings(args)


if __name__ == "__main__":
    main()
