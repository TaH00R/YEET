import argparse
from math import hypot
from pathlib import Path
from time import perf_counter

import cv2

from yeet.vision.detectors.entity_verification import bbox_iou
from yeet.vision.production import create_production_perception


def containment(source, target):
    ax, ay, aw, ah = source
    bx, by, bw, bh = target

    intersection = max(
        0,
        min(ax + aw, bx + bw) - max(ax, bx),
    ) * max(
        0,
        min(ay + ah, by + bh) - max(ay, by),
    )

    return intersection / (aw * ah)


def distance(bbox, anchor):
    x, y, w, h = bbox
    ax, ay = anchor

    return hypot(
        x + w / 2 - ax,
        y + h / 2 - ay,
    )


def hypotheses(image, candidate, sling, loaded):
    height, width = image.shape[:2]

    extent = max(sling.bbox[2:])

    x, y, w, h = candidate.bbox

    if loaded:
        cx, cy = sling.anchor
        base_size = max(round(extent * 0.26), w, h)
        offset = max(1, round(extent * 0.06))
    else:
        cx = x + w / 2
        cy = y + h / 2
        base_size = max(w, h)
        offset = max(1, round(extent * 0.10))

    sizes = sorted(
        {max(6, round(base_size * factor)) for factor in (0.85, 1.0, 1.15, 1.30)}
    )

    boxes = set()

    for size in sizes:
        for dx in (-offset, 0, offset):
            for dy in (-offset, 0, offset):
                left = round(cx + dx - size / 2)
                top = round(cy + dy - size / 2)

                if (
                    left >= 0
                    and top >= 0
                    and left + size <= width
                    and top + size <= height
                ):
                    boxes.add((left, top, size, size))

    return tuple(sorted(boxes))


def inspect_candidate(
    image,
    rejected,
    sling,
    verifier,
    verified,
    terrain_mask,
    loaded,
):
    candidate = rejected.candidate

    extent = max(sling.bbox[2:])

    boxes = hypotheses(
        image,
        candidate,
        sling,
        loaded,
    )

    measurements = []
    passed = []
    comparisons = 0

    min_score = 0.76 if loaded else 0.78
    min_margin = 0.04
    min_containment = 0.65 if loaded else 0.40

    start = perf_counter()

    for box in boxes:
        result = verifier.loaded_classifier.classify(
            image,
            box,
        )

        comparisons += result.comparisons

        best = result.best

        if best is None:
            continue

        coverage = containment(
            candidate.bbox,
            best.bbox,
        )

        measurements.append(
            (
                best,
                result.margin,
                coverage,
                box,
            )
        )

        if best.species != candidate.kind:
            continue

        if best.score < min_score:
            continue

        if result.margin < min_margin:
            continue

        if coverage < min_containment:
            continue

        if not extent * 0.16 <= max(best.bbox[2:]) <= extent * 0.65:
            continue

        if loaded and distance(best.bbox, sling.anchor) > extent * 0.22:
            continue

        if any(
            bbox_iou(best.bbox, entity.bbox) > verifier.config.entity_iou
            for entity in verified
        ):
            continue

        decision = verifier.policy.evaluate(
            candidate=candidate,
            species=best.species,
            bbox=best.bbox,
            score=best.score,
            margin=result.margin,
            slingshot=sling,
            pig_candidates=(),
            terrain_mask=terrain_mask,
        )

        expected_context = "loaded" if loaded else "queue"

        if not decision.accepted:
            continue

        if decision.context != expected_context:
            continue

        passed.append(
            (
                best,
                result.margin,
                coverage,
                box,
            )
        )

    elapsed = (perf_counter() - start) * 1000

    measurements.sort(
        key=lambda item: (
            -item[0].score,
            -item[1],
        )
    )

    passed.sort(
        key=lambda item: (
            -item[0].score,
            -item[1],
        )
    )

    print(f"\nCandidate: {candidate.kind} {candidate.bbox}")
    print(f"Context: {'loaded' if loaded else 'queue'}")
    print(f"Original reason: {rejected.reason}")
    print(f"Original score: {rejected.best_score:.6f}")
    print(f"Original margin: {rejected.margin:.6f}")
    print(f"Hypotheses: {len(boxes)}")
    print(f"Comparisons: {comparisons}")

    print("\nTop unfiltered matches:")

    for best, margin, coverage, box in measurements[:3]:
        print(
            f"  {best.species} "
            f"score={best.score:.6f} "
            f"margin={margin:.6f} "
            f"coverage={coverage:.4f} "
            f"bbox={best.bbox} "
            f"probe={box}"
        )

    print("\nAccepted hypotheses:")

    for best, margin, coverage, box in passed[:5]:
        print(
            f"  {best.species} "
            f"score={best.score:.6f} "
            f"margin={margin:.6f} "
            f"coverage={coverage:.4f} "
            f"bbox={best.bbox} "
            f"probe={box}"
        )

    print(f"Accepted count: {len(passed)}")
    print(f"Recoverable: {bool(passed)}")
    print(f"Search latency: {elapsed:.3f} ms")

    return bool(passed)


def inspect(path, templates, sprites):
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    engine = create_production_perception(
        templates,
        sprites,
        include_blocks=False,
    )

    sling = engine.slingshot_detector.detect(image)

    if sling is None:
        print(f"Slingshot unavailable: {path}")
        return

    entities = engine.entity_engine

    terrain = entities.terrain_segmenter.reconstruct(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )

    terrain_mask = terrain.terrain.mask if terrain.diagnostics.reliable else None

    baseline = entities.analyze(
        image,
        sling,
        terrain_mask=terrain_mask,
    )

    extent = max(sling.bbox[2:])

    print(f"\n========== {path.name} ==========")
    print(f"Baseline birds: {baseline.bird_count}")
    print(f"Baseline pigs: {baseline.pig_count}")
    print(f"Loaded: {baseline.loaded_bird is not None}")

    recoverable = 0

    for rejected in baseline.verification.rejected:
        candidate = rejected.candidate

        if candidate.kind == "pig":
            continue

        loaded = distance(candidate.bbox, sling.anchor) <= extent * 0.22

        if loaded:
            if baseline.loaded_bird is not None:
                continue

            if rejected.reason not in (
                "loaded_species_conflict",
                "loaded_low_score",
                "loaded_ambiguous",
                "loaded_fragment",
            ):
                continue

            if min(candidate.bbox[2:]) < extent * 0.08:
                continue

            if not extent * 0.10 <= max(candidate.bbox[2:]) <= extent * 0.65:
                continue

        else:
            if rejected.reason not in ("low_score", "ambiguous"):
                continue

            if rejected.best_kind != candidate.kind:
                continue

            if rejected.best_score < 0.66:
                continue

            if not entities.verifier.policy.queue_geometry_supported(
                candidate,
                candidate.kind,
                candidate.bbox,
                sling,
            ):
                continue

        recoverable += int(
            inspect_candidate(
                image,
                rejected,
                sling,
                entities.verifier,
                baseline.verification.entities,
                terrain_mask,
                loaded,
            )
        )

    print("\n========== FRAME SUMMARY ==========")
    print(f"Baseline birds: {baseline.bird_count}")
    print(f"Recoverable candidates: {recoverable}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("images", nargs="+", type=Path)

    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("data/templates"),
    )

    parser.add_argument(
        "--sprites",
        type=Path,
        default=Path("data/assets/game_sprites"),
    )

    args = parser.parse_args()

    for path in args.images:
        inspect(
            path,
            args.templates,
            args.sprites,
        )


if __name__ == "__main__":
    main()
