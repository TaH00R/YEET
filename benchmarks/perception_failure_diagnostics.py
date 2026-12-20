import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2

from yeet.vision.production import create_production_perception


def trace(stack, obj, method, reporter):
    original = getattr(obj, method)

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        reporter(result, args, kwargs)
        return result

    stack.enter_context(patch.object(obj, method, wrapped))


def report_detections(label, detections):
    print(f"\n========== {label} ==========")

    for detection in detections:
        print(f"{detection.kind:10s} bbox={detection.bbox} score={detection.score:.6f}")


def report_appearance(label, result, bbox):
    appearance = getattr(result, "appearance", result)

    print(f"\n[{label}] Input: {bbox}")

    if appearance.best is None:
        print("No appearance match")
        return

    best = appearance.best

    print(
        f"Best: {best.species} "
        f"score={best.score:.6f} "
        f"margin={appearance.margin:.6f} "
        f"bbox={best.bbox} "
        f"accepted={appearance.accepted}"
    )

    for alternative in appearance.alternatives[:3]:
        print(
            f"  Alternative: {alternative.species} "
            f"score={alternative.score:.6f} "
            f"bbox={alternative.bbox}"
        )


def report_policy(result, _, kwargs):
    candidate = kwargs["candidate"]

    print(
        f"[POLICY] "
        f"{candidate.kind} -> {kwargs['species']} "
        f"bbox={candidate.bbox} "
        f"context={result.context} "
        f"accepted={result.accepted} "
        f"reason={result.reason} "
        f"terrain={result.terrain_overlap:.6f}"
    )


def report_verification(result, _, __):
    print("\n========== VERIFIED ENTITIES ==========")

    for entity in result.entities:
        print(
            f"{entity.kind:10s} "
            f"context={entity.context:8s} "
            f"bbox={entity.bbox} "
            f"score={entity.score:.6f} "
            f"margin={entity.margin:.6f}"
        )

    print("\n========== REJECTED ENTITIES ==========")

    for rejected in result.rejected:
        print(
            f"{rejected.candidate.kind:10s} "
            f"bbox={rejected.candidate.bbox} "
            f"reason={rejected.reason} "
            f"best={rejected.best_kind} "
            f"score={rejected.best_score:.6f} "
            f"margin={rejected.margin:.6f}"
        )

    print(f"Candidate duplicates: {result.candidate_duplicates}")
    print(f"Entity duplicates: {result.entity_duplicates}")
    print(f"Budget dropped: {result.budget_dropped}")
    print(f"Comparisons: {result.comparisons}")


def report_reconciliation(result, _, __):
    print("\n========== RECONCILIATION ==========")

    for fragment in result.fragments:
        print(
            f"Suppressed: {fragment.fragment.kind} "
            f"{fragment.fragment.bbox} "
            f"parent={fragment.parent.kind} "
            f"{fragment.parent.bbox} "
            f"containment={fragment.containment:.6f} "
            f"area_ratio={fragment.area_ratio:.6f}"
        )

    print(f"Removed: {result.removed_count}")


def diagnose(path, templates, sprites, expected_birds, expected_pigs):
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    engine = create_production_perception(
        templates,
        sprites,
        include_blocks=False,
    )

    sling = engine.slingshot_detector.detect(image)

    print(f"\n{'=' * 60}")
    print(f"FRAME: {path.name}")
    print(f"{'=' * 60}")

    if sling is None:
        print("Slingshot detection failed")
        return False

    print(f"Slingshot: {sling.bbox}")
    print(f"Anchor: {sling.anchor}")
    print(f"Score: {sling.score:.6f}")

    entities = engine.entity_engine
    verifier = entities.verifier

    with ExitStack() as stack:
        trace(
            stack,
            entities.bird_detector,
            "detect_hsv",
            lambda result, args, kwargs: report_detections(
                "RAW BIRDS",
                result.detections,
            ),
        )

        trace(
            stack,
            entities.associator,
            "associate",
            lambda result, args, kwargs: report_detections(
                "ASSOCIATED BIRDS",
                result.detections,
            ),
        )

        trace(
            stack,
            entities.recovery,
            "recover",
            lambda result, args, kwargs: report_detections(
                "RECOVERED CANDIDATES",
                result.candidates,
            ),
        )

        trace(
            stack,
            verifier.classifier,
            "classify",
            lambda result, args, kwargs: report_appearance(
                "PRIMARY CLASSIFIER",
                result,
                args[1],
            ),
        )

        trace(
            stack,
            verifier.loaded_classifier,
            "classify",
            lambda result, args, kwargs: report_appearance(
                "LOADED RECOVERY",
                result,
                args[1],
            ),
        )

        trace(
            stack,
            verifier.policy,
            "evaluate",
            report_policy,
        )

        trace(
            stack,
            verifier,
            "_recover_loaded",
            lambda result, args, kwargs: print(
                f"\nLoaded recovery comparisons: {result}"
            ),
        )

        trace(
            stack,
            verifier,
            "verify",
            report_verification,
        )

        trace(
            stack,
            entities.reconciler,
            "reconcile",
            report_reconciliation,
        )

        result = entities.analyze(image, sling)

    loaded = result.loaded_bird

    print("\n========== FINAL RESULT ==========")
    print(f"Raw birds: {result.raw_bird_count}")
    print(f"Associated birds: {result.associated_bird_count}")
    print(f"Recovered candidates: {result.recovered_candidates}")
    print(f"Terrain reliable: {result.terrain_reliable}")
    print(f"Final birds: {result.bird_count}")
    print(f"Final pigs: {result.pig_count}")
    print(f"Loaded: {loaded is not None}")

    if loaded is not None:
        print(f"Loaded species: {loaded.kind}")
        print(f"Loaded bbox: {loaded.bbox}")

    print(f"Total latency: {result.timings.total_ms:.3f} ms")

    passed = (
        result.bird_count == expected_birds
        and result.pig_count == expected_pigs
        and loaded is not None
        and loaded.kind == "red"
    )

    print(f"Regression: {passed}")

    return passed


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--birds", type=int, default=3)
    parser.add_argument("--pigs", type=int, default=1)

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

    results = [
        diagnose(path, args.templates, args.sprites, args.birds, args.pigs)
        for path in args.images
    ]

    passed = sum(results)

    print("\n========== SUMMARY ==========")
    print(f"Passed: {passed}/{len(results)}")
    print(f"Failed: {len(results) - passed}")


if __name__ == "__main__":
    main()
