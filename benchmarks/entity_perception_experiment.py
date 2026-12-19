import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.adaptive_terrain import (
    AdaptiveTerrainSegmenter,
)
from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotDetector,
)
from yeet.vision.detectors.bird_recovery import (
    BirdCandidateRecovery,
)
from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
    universal_profiles,
)
from yeet.vision.detectors.candidate_pigs import (
    CandidatePigDetector,
)
from yeet.vision.detectors.contextual_birds import (
    BirdSearchConfig,
    ContextualBirdDetector,
)
from yeet.vision.detectors.contextual_verification import (
    ContextualVerificationPolicy,
)
from yeet.vision.detectors.entity_verification import (
    EntityVerifier,
)
from yeet.vision.detectors.hybrid_pigs import (
    HybridPigDetector,
)
from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceClassifier,
    ShortlistConfig,
)
from yeet.vision.detectors.pigs import PigDetector
from yeet.vision.entity_perception import (
    EntityPerceptionEngine,
)
from yeet.vision.sprite_registry import SpriteRegistry


def draw_box(
    image,
    bbox,
    label,
    colour,
):
    x, y, w, h = bbox

    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        colour,
        2,
    )

    cv2.putText(
        image,
        label,
        (x, max(12, y - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        colour,
        1,
        cv2.LINE_AA,
    )


def serialize_verified(entity):
    return {
        "kind": entity.kind,
        "bbox": entity.bbox,
        "score": entity.score,
        "margin": entity.margin,
        "sprite": entity.sprite_name,
        "original_kind": entity.original_kind,
        "original_bbox": entity.original_bbox,
        "context": entity.context,
    }


def serialize_rejected(entity):
    return {
        "kind": entity.candidate.kind,
        "bbox": entity.candidate.bbox,
        "candidate_score": entity.candidate.score,
        "reason": entity.reason,
        "best_kind": entity.best_kind,
        "best_score": entity.best_score,
        "margin": entity.margin,
    }


def serialize_slingshot(slingshot):
    if slingshot is None:
        return None

    return {
        "bbox": slingshot.bbox,
        "anchor": slingshot.anchor,
        "score": slingshot.score,
        "scale": slingshot.scale,
    }


def latency_summary(samples):
    values = np.asarray(
        samples,
        dtype=np.float64,
    )

    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def report_samples(
    label,
    samples,
):
    summary = latency_summary(samples)

    print(
        f"{label:20s} "
        f"mean={summary['mean']:.3f} ms "
        f"median={summary['median']:.3f} ms "
        f"p95={summary['p95']:.3f} ms "
        f"p99={summary['p99']:.3f} ms"
    )

    return summary


def save_results(
    image,
    result,
    slingshot,
    output,
    latency,
    baseline_birds,
    baseline_pigs,
    deterministic,
    accounting_valid,
    slingshot_ms,
):
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    verified = image.copy()
    rejected = image.copy()
    combined = image.copy()

    verification = result.verification

    for entity in verification.entities:
        if entity.kind == "pig":
            colour = (0, 220, 0)

        elif entity.context == "loaded":
            colour = (0, 220, 255)

        else:
            colour = (255, 180, 0)

        label = f"{entity.kind} {entity.score:.2f} [{entity.context}]"

        draw_box(
            verified,
            entity.bbox,
            label,
            colour,
        )

        draw_box(
            combined,
            entity.bbox,
            label,
            colour,
        )

    for entity in verification.rejected:
        label = f"{entity.candidate.kind}:{entity.reason}"

        draw_box(
            rejected,
            entity.candidate.bbox,
            label,
            (0, 0, 255),
        )

        draw_box(
            combined,
            entity.candidate.bbox,
            label,
            (0, 0, 255),
        )

    if slingshot is not None:
        draw_box(
            combined,
            slingshot.bbox,
            "slingshot",
            (0, 255, 255),
        )

        ax, ay = slingshot.anchor

        cv2.circle(
            combined,
            (round(ax), round(ay)),
            4,
            (0, 255, 255),
            -1,
        )

    images = {
        "original.png": image,
        "verified.png": verified,
        "rejected.png": rejected,
        "combined.png": combined,
    }

    for filename, frame in images.items():
        destination = output / filename

        if not cv2.imwrite(
            str(destination),
            frame,
        ):
            raise OSError(f"Cannot write {destination}")

    loaded = result.loaded_bird

    payload = {
        "baseline_bird_count": baseline_birds,
        "baseline_pig_count": baseline_pigs,
        "bird_count": result.bird_count,
        "pig_count": result.pig_count,
        "raw_bird_count": result.raw_bird_count,
        "raw_pig_count": result.raw_pig_count,
        "associated_bird_count": (result.associated_bird_count),
        "recovered_candidates": (result.recovered_candidates),
        "terrain_reliable": (result.terrain_reliable),
        "bird_region_fraction": (result.bird_region_fraction),
        "used_fallback": result.used_fallback,
        "input_candidates": (verification.input_count),
        "candidate_duplicates": (verification.candidate_duplicates),
        "entity_duplicates": (verification.entity_duplicates),
        "budget_dropped": (verification.budget_dropped),
        "reclassified_count": (verification.reclassified_count),
        "template_comparisons": (verification.comparisons),
        "deterministic": deterministic,
        "accounting_valid": accounting_valid,
        "slingshot_localization_ms": slingshot_ms,
        "slingshot": serialize_slingshot(slingshot),
        "loaded_bird": (serialize_verified(loaded) if loaded is not None else None),
        "latency_ms": latency,
        "entities": [serialize_verified(entity) for entity in verification.entities],
        "rejected": [serialize_rejected(entity) for entity in verification.rejected],
    }

    (output / "report.json").write_text(
        json.dumps(
            payload,
            indent=2,
        ),
        encoding="utf-8",
    )

    return payload


def validate_pipeline(engine):
    if not isinstance(
        engine.pig_detector,
        CandidatePigDetector,
    ):
        raise TypeError("Candidate-first pig detection is not enabled")

    if not isinstance(
        engine.verifier.policy,
        ContextualVerificationPolicy,
    ):
        raise TypeError("Contextual verification is not enabled")

    if not isinstance(
        engine.recovery,
        BirdCandidateRecovery,
    ):
        raise TypeError("Bird recovery is not enabled")

    if not isinstance(
        engine.terrain_segmenter,
        AdaptiveTerrainSegmenter,
    ):
        raise TypeError("Adaptive terrain reconstruction is not enabled")


def evaluate_scene(
    image_path,
    engine,
    slingshot_detector,
    iterations,
    output,
):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read {image_path}")

    print(f"\n========== {image_path} ==========")

    print(f"Resolution: {image.shape[1]}x{image.shape[0]}")

    start = perf_counter_ns()

    slingshot = slingshot_detector.detect(image)

    sling_ms = (perf_counter_ns() - start) / 1e6

    print(f"Slingshot localization: {sling_ms:.3f} ms")

    if slingshot is None:
        print("Slingshot: not found")

    else:
        print(f"Slingshot: {slingshot.bbox}")

        print(f"Anchor: {slingshot.anchor}")

        print(f"Score: {slingshot.score:.4f}")

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    baseline_birds = BirdDetector().detect_hsv(hsv)

    baseline_pigs = PigDetector().detect_hsv(hsv)

    engine.verifier.classifier.clear_cache()

    result = engine.analyze(
        image,
        slingshot,
        recover_birds=True,
    )

    cold_ms = result.timings.total_ms

    print("\nCOUNTS")

    print(f"Baseline birds: {baseline_birds.count}")

    print(f"Baseline pigs: {baseline_pigs.count}")

    print(f"Contextual bird candidates: {result.raw_bird_count}")

    print(f"Associated bird candidates: {result.associated_bird_count}")

    print(f"Recovered bird candidates: {result.recovered_candidates}")

    print(f"Pig candidates: {result.raw_pig_count}")

    print(f"Verified birds: {result.bird_count}")

    print(f"Verified pigs: {result.pig_count}")

    print(f"Terrain reliable: {result.terrain_reliable}")

    loaded = result.loaded_bird

    if loaded is None:
        print("Loaded bird: not found")

    else:
        print(
            f"Loaded bird: "
            f"{loaded.kind} "
            f"bbox={loaded.bbox} "
            f"score={loaded.score:.4f} "
            f"margin={loaded.margin:.4f}"
        )

    verification = result.verification

    print("\nVERIFICATION")

    print(f"Input candidates: {verification.input_count}")

    print(f"Candidate duplicates: {verification.candidate_duplicates}")

    print(f"Entity duplicates: {verification.entity_duplicates}")

    print(f"Reclassified: {verification.reclassified_count}")

    print(f"Rejected: {len(verification.rejected)}")

    print(f"Budget dropped: {verification.budget_dropped}")

    print(f"Template comparisons: {verification.comparisons}")

    print(f"Bird search fraction: {result.bird_region_fraction:.2%}")

    print(f"Full-frame fallback: {result.used_fallback}")

    print("\nSPECIES")

    species = Counter(entity.kind for entity in verification.entities)

    for kind, count in sorted(species.items()):
        print(f"  {kind}: {count}")

    print("\nCONTEXTS")

    contexts = Counter(entity.context for entity in verification.entities)

    for context, count in sorted(contexts.items()):
        print(f"  {context}: {count}")

    print("\nENTITIES")

    for entity in verification.entities:
        print(
            f"  {entity.original_kind} "
            f"-> {entity.kind} "
            f"bbox={entity.bbox} "
            f"score={entity.score:.4f} "
            f"margin={entity.margin:.4f} "
            f"context={entity.context}"
        )

    print("\nREJECTION SUMMARY")

    reasons = Counter(entity.reason for entity in verification.rejected)

    for reason, count in sorted(reasons.items()):
        print(f"  {reason}: {count}")

    print("\nREJECTED CANDIDATES")

    for entity in verification.rejected:
        print(
            f"  {entity.candidate.kind} "
            f"-> {entity.best_kind} "
            f"bbox={entity.candidate.bbox} "
            f"score={entity.best_score:.4f} "
            f"margin={entity.margin:.4f} "
            f"reason={entity.reason}"
        )

    samples = {
        "Conversion": [],
        "Bird detection": [],
        "Pig detection": [],
        "Association": [],
        "Recovery": [],
        "Terrain": [],
        "Verification": [],
        "Total": [],
    }

    expected = result.verification

    stable = True

    for _ in range(iterations):
        repeated = engine.analyze(
            image,
            slingshot,
            recover_birds=True,
        )

        timings = repeated.timings

        samples["Conversion"].append(timings.conversion_ms)

        samples["Bird detection"].append(timings.birds_ms)

        samples["Pig detection"].append(timings.pigs_ms)

        samples["Association"].append(timings.association_ms)

        samples["Recovery"].append(timings.recovery_ms)

        samples["Terrain"].append(timings.terrain_ms)

        samples["Verification"].append(timings.verification_ms)

        samples["Total"].append(timings.total_ms)

        stable &= repeated.verification == expected

    print("\nLATENCY")

    print(f"Cold perception: {cold_ms:.3f} ms")

    latency = {}

    for label, values in samples.items():
        latency[label] = report_samples(
            label,
            values,
        )

    total_median = latency["Total"]["median"]

    throughput = 1000.0 / total_median if total_median > 0 else 0.0

    print(f"Median-based throughput: {throughput:.2f} frames/s")

    print(f"Initial localization + cold perception: {sling_ms + cold_ms:.3f} ms")

    print("\nSTAGE DISTRIBUTION")

    for label, summary in latency.items():
        if label == "Total":
            continue

        fraction = summary["mean"] / latency["Total"]["mean"] * 100

        print(f"  {label:20s} {fraction:.2f}%")

    cache = engine.verifier.classifier.cache_info()

    accesses = cache.hits + cache.misses

    print("\nAPPEARANCE CACHE")

    print(f"Entries: {cache.currsize}")
    print(f"Hits: {cache.hits}")
    print(f"Misses: {cache.misses}")

    if accesses:
        print(f"Hit rate: {cache.hits / accesses:.2%}")

    accounted = (
        len(verification.entities)
        + len(verification.rejected)
        + verification.candidate_duplicates
        + verification.entity_duplicates
    )

    accounting_valid = accounted == verification.input_count

    print("\nINVARIANTS")

    print(f"Deterministic output: {stable}")

    print(f"Candidate accounting: {accounting_valid}")

    print(f"At most one loaded bird: {contexts.get('loaded', 0) <= 1}")

    payload = save_results(
        image=image,
        result=result,
        slingshot=slingshot,
        output=output,
        latency=latency,
        baseline_birds=baseline_birds.count,
        baseline_pigs=baseline_pigs.count,
        deterministic=stable,
        accounting_valid=accounting_valid,
        slingshot_ms=sling_ms,
    )

    print(f"\nResults saved: {output}")

    return {
        "image": str(image_path),
        "bird_count": result.bird_count,
        "pig_count": result.pig_count,
        "loaded_bird": (loaded.kind if loaded is not None else None),
        "recovered_candidates": (result.recovered_candidates),
        "terrain_reliable": (result.terrain_reliable),
        "median_ms": total_median,
        "p95_ms": latency["Total"]["p95"],
        "cold_ms": cold_ms,
        "deterministic": stable,
        "accounting_valid": accounting_valid,
        "report": payload,
    }


def print_summary(results):
    print("\n========== FINAL SUMMARY ==========")

    print(
        f"{'Scene':25s} "
        f"{'Birds':>6s} "
        f"{'Pigs':>6s} "
        f"{'Loaded':>10s} "
        f"{'Median':>12s} "
        f"{'P95':>12s}"
    )

    for index, result in enumerate(
        results,
        start=1,
    ):
        name = f"{index:02d}_{Path(result['image']).stem}"

        loaded = result["loaded_bird"] or "none"

        print(
            f"{name:25s} "
            f"{result['bird_count']:6d} "
            f"{result['pig_count']:6d} "
            f"{loaded:>10s} "
            f"{result['median_ms']:9.3f} ms "
            f"{result['p95_ms']:9.3f} ms"
        )

    print(f"\nAll deterministic: {all(item['deterministic'] for item in results)}")

    print(f"All accounting valid: {all(item['accounting_valid'] for item in results)}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--sprites",
        type=Path,
        default=Path("data/assets/game_sprites"),
    )

    parser.add_argument(
        "--slingshot",
        type=Path,
        default=Path("data/templates/slingshot.png"),
    )

    parser.add_argument(
        "--pig-templates",
        type=Path,
        default=Path("data/templates/pigs"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/contextual_perception"),
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("--iterations must be positive")

    template = cv2.imread(str(args.slingshot))

    if template is None:
        raise ValueError(f"Cannot read {args.slingshot}")

    registry = SpriteRegistry(args.sprites)

    if registry.missing_species:
        raise RuntimeError(f"Missing sprite species: {registry.missing_species}")

    classifier = OptimizedAppearanceClassifier(
        registry,
        shortlist_config=ShortlistConfig(
            species_limit=2,
            templates_per_species=2,
        ),
    )

    birds = ContextualBirdDetector(
        BirdDetector(
            BirdDetectorConfig(
                profiles=universal_profiles(),
            )
        ),
        BirdSearchConfig(
            min_slingshot_score=0.0,
        ),
    )

    pigs = CandidatePigDetector(
        baseline=PigDetector(),
        recovery=HybridPigDetector(args.pig_templates),
    )

    policy = ContextualVerificationPolicy()

    verifier = EntityVerifier(
        classifier,
        policy=policy,
    )

    recovery = BirdCandidateRecovery()

    terrain = AdaptiveTerrainSegmenter()

    engine = EntityPerceptionEngine(
        bird_detector=birds,
        pig_detector=pigs,
        verifier=verifier,
        recovery=recovery,
        terrain_segmenter=terrain,
    )

    validate_pipeline(engine)

    slingshot_detector = AdaptiveSlingshotDetector(template)

    print("========== CONTEXTUAL ENTITY PERCEPTION ==========")

    print(f"Sprites: {registry.count}")

    print(f"Missing species: {registry.missing_species}")

    print(f"Recognition templates: {len(classifier.templates)}")

    print("\nPIPELINE CONFIGURATION")

    print(f"Bird detector: {type(engine.bird_detector).__name__}")

    print(f"Pig detector: {type(engine.pig_detector).__name__}")

    print(f"Verification policy: {type(engine.verifier.policy).__name__}")

    print(f"Bird recovery: {type(engine.recovery).__name__}")

    print(f"Terrain segmenter: {type(engine.terrain_segmenter).__name__}")

    print(f"Appearance classifier: {type(classifier).__name__}")

    print(f"Slingshot detector: {type(slingshot_detector).__name__}")

    results = []

    for index, path in enumerate(
        args.images,
        start=1,
    ):
        result = evaluate_scene(
            image_path=path,
            engine=engine,
            slingshot_detector=slingshot_detector,
            iterations=args.iterations,
            output=(args.output / f"{index:02d}_{path.stem}"),
        )

        results.append(result)

    print_summary(results)

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (args.output / "summary.json").write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
