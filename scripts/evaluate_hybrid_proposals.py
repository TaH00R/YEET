import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2

from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
    bbox_iou,
)
from yeet.vision.detectors.species_router import buried_entities
from yeet.vision.production import create_production_perception


def serialize_entity(entity):
    return {
        "kind": entity.kind,
        "bbox": [int(value) for value in entity.bbox],
        "score": float(entity.score),
        "margin": float(entity.margin),
        "context": entity.context,
    }


def make_candidate(entity, width, height):
    x, y, w, h = entity["bbox"]

    x0 = max(0, round(x))
    y0 = max(0, round(y))

    x1 = min(width, round(x + w))
    y1 = min(height, round(y + h))

    if x1 <= x0 or y1 <= y0:
        return None

    return EntityCandidate(
        kind=entity["kind"],
        bbox=(x0, y0, x1 - x0, y1 - y0),
        score=float(entity["score"]),
    )


def partition_proposals(proposals, baseline):
    agreements = []
    conflicts = []
    novel = []

    used = set()

    for candidate in sorted(
        proposals,
        key=lambda item: item.score,
        reverse=True,
    ):
        overlaps = [
            (index, entity, bbox_iou(candidate.bbox, entity.bbox))
            for index, entity in enumerate(baseline)
        ]

        matching = [
            item
            for item in overlaps
            if item[0] not in used
            and item[1].kind == candidate.kind
            and item[2] >= 0.35
        ]

        if matching:
            index, entity, overlap = max(
                matching,
                key=lambda item: item[2],
            )

            used.add(index)

            agreements.append(
                {
                    "kind": candidate.kind,
                    "bbox": list(candidate.bbox),
                    "learned_score": candidate.score,
                    "classical_score": float(entity.score),
                    "iou": float(overlap),
                }
            )

        elif any(overlap >= 0.35 for _, _, overlap in overlaps):
            conflicts.append(candidate)

        else:
            novel.append(candidate)

    return agreements, conflicts, novel


def verify_novel(engine, image, sling, terrain, candidates, baseline):
    if not candidates:
        return [], Counter()

    result = engine.entity_engine.verifier.verify(
        image,
        tuple(candidates),
        slingshot=sling,
        terrain_mask=terrain,
    )

    rejected = Counter(str(entity.reason) for entity in result.rejected)

    accepted = []

    for entity in sorted(
        result.entities,
        key=lambda item: item.score,
        reverse=True,
    ):
        if entity.kind != entity.original_kind:
            rejected["species_disagreement"] += 1
            continue

        if bbox_iou(entity.bbox, entity.original_bbox) < 0.20:
            rejected["localization_disagreement"] += 1
            continue

        if any(
            bbox_iou(entity.bbox, previous.bbox) >= 0.35
            for previous in (*baseline, *accepted)
        ):
            rejected["existing_entity_overlap"] += 1
            continue

        if entity.context == "loaded" and any(
            previous.context == "loaded" for previous in (*baseline, *accepted)
        ):
            rejected["loaded_slot_conflict"] += 1
            continue

        accepted.append(entity)

    return accepted, rejected


def evaluate_frame(engine, image, record):
    sling = engine.slingshot_detector.detect(image)

    if sling is None:
        return None

    entity_engine = engine.entity_engine

    terrain = None

    if entity_engine.terrain_segmenter is not None:
        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        result = entity_engine.terrain_segmenter.reconstruct(rgb)

        if result.diagnostics.reliable:
            terrain = result.terrain.mask

    classical = entity_engine.analyze(
        image,
        sling,
        terrain_mask=terrain,
    )

    baseline = tuple(classical.verification.entities)

    height, width = image.shape[:2]

    proposals = []

    for entity in record["entities"]:
        candidate = make_candidate(
            entity,
            width,
            height,
        )

        if candidate is not None:
            proposals.append(candidate)

    agreements, conflicts, novel = partition_proposals(
        proposals,
        baseline,
    )

    accepted, rejected = verify_novel(
        engine,
        image,
        sling,
        terrain,
        novel,
        baseline,
    )

    hybrid = [*baseline, *accepted]

    return {
        "classical_count": len(baseline),
        "learned_count": len(proposals),
        "agreements": agreements,
        "conflicts": len(conflicts),
        "novel": len(novel),
        "additional": [serialize_entity(entity) for entity in accepted],
        "rejected": dict(rejected),
        "classical": [serialize_entity(entity) for entity in baseline],
        "hybrid": [serialize_entity(entity) for entity in hybrid],
        "buried": buried_entities(record["entities"], terrain),
    }


def draw_overlay(image, result):
    canvas = image.copy()

    groups = (
        ("CV", result["classical"], (255, 180, 80)),
        ("ML+", result["additional"], (50, 230, 60)),
    )

    for prefix, entities, color in groups:
        for entity in entities:
            x, y, w, h = entity["bbox"]

            cv2.rectangle(
                canvas,
                (x, y),
                (x + w, y + h),
                color,
                2,
            )

            cv2.putText(
                canvas,
                f"{prefix} {entity['kind']}",
                (x, max(12, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                color,
                1,
            )

    return canvas


def run(args):
    records = json.loads(args.input.read_text())

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output not empty: {args.output}")

    args.output.mkdir(parents=True, exist_ok=True)

    overlays = args.output / "overlays"
    overlays.mkdir()

    engine = create_production_perception(
        templates=Path("data/templates"),
        sprites=Path("data/assets/game_sprites"),
        refined=True,
        include_blocks=False,
    )

    totals = Counter()
    rejection_counts = Counter()
    results = []

    print("========== HYBRID SHADOW EVALUATION ==========")

    for index, record in enumerate(records, start=1):
        image = cv2.imread(record["source"])

        if image is None:
            raise OSError(f"Unable to read {record['source']}")

        started = perf_counter()

        result = evaluate_frame(
            engine,
            image,
            record,
        )

        if result is None:
            totals["skipped"] += 1
            continue

        latency = (perf_counter() - started) * 1000

        result["source"] = record["source"]
        result["latency_ms"] = latency

        results.append(result)

        totals["frames"] += 1
        totals["classical"] += result["classical_count"]
        totals["learned"] += result["learned_count"]
        totals["agreements"] += len(result["agreements"])
        totals["conflicts"] += result["conflicts"]
        totals["novel"] += result["novel"]
        totals["additional"] += len(result["additional"])
        totals["hybrid"] += len(result["hybrid"])

        rejection_counts.update(result["rejected"])

        destination = overlays / f"{index:03d}.png"

        if not cv2.imwrite(
            str(destination),
            draw_overlay(image, result),
        ):
            raise OSError(f"Unable to write {destination}")

        print(
            f"[{index:02d}] "
            f"classical={result['classical_count']:2d} "
            f"learned={result['learned_count']:2d} "
            f"agreed={len(result['agreements']):2d} "
            f"novel={result['novel']:2d} "
            f"additional={len(result['additional']):2d} "
            f"hybrid={len(result['hybrid']):2d} "
            f"latency={latency:.2f} ms"
        )

    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\n========== HYBRID SUMMARY ==========")

    for key, value in totals.items():
        print(f"{key}: {value}")

    print("\n========== REJECTION REASONS ==========")

    for reason, count in rejection_counts.most_common():
        print(f"{reason:28s}: {count}")

    print(f"\nOutput: {args.output}")
    print("Execution policy: SHADOW ONLY")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/detection/inference/full_v1/predictions.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detection/hybrid/shadow_v1"),
    )

    run(parser.parse_args())


if __name__ == "__main__":
    main()
