import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2

from yeet.vision.detectors.cached_appearance import (
    CachedAppearanceClassifier,
)
from yeet.vision.detectors.cascaded_face_appearance import (
    CascadedFaceAppearanceClassifier,
)
from yeet.vision.detectors.entity_verification import (
    bbox_iou,
)
from yeet.vision.detectors.pig_face_recovery import (
    PigFaceRecovery,
)
from yeet.vision.detectors.sprite_appearance import (
    SpriteAppearanceClassifier,
)
from yeet.vision.sprite_registry import SpriteRegistry

INPUT = Path("data/detection/hybrid/independent_v1/results.json")

REPEATS = 20
MATCH_THRESHOLD = 0.50


def measure(engine, image, existing):
    started = perf_counter()

    result = engine.recover(
        image,
        existing=existing,
    )

    latency = (perf_counter() - started) * 1000

    return result, latency


def compare_entities(first, second, threshold=MATCH_THRESHOLD):
    candidates = []

    for first_index, first_entity in enumerate(first):
        for second_index, second_entity in enumerate(second):
            overlap = bbox_iou(
                first_entity.bbox,
                second_entity.bbox,
            )

            if overlap >= threshold:
                candidates.append((overlap, first_index, second_index))

    matched_first = set()
    matched_second = set()
    overlaps = []

    for overlap, first_index, second_index in sorted(
        candidates,
        reverse=True,
    ):
        if first_index in matched_first:
            continue

        if second_index in matched_second:
            continue

        matched_first.add(first_index)
        matched_second.add(second_index)

        overlaps.append(overlap)

    lost = [
        entity.bbox for index, entity in enumerate(first) if index not in matched_first
    ]

    additional = [
        entity.bbox
        for index, entity in enumerate(second)
        if index not in matched_second
    ]

    return {
        "matched": len(matched_first),
        "lost": lost,
        "additional": additional,
        "mean_iou": (sum(overlaps) / len(overlaps) if overlaps else 0.0),
        "equivalent": not lost and not additional,
    }


def main():
    registry = SpriteRegistry(Path("data/assets/game_sprites"))

    records = json.loads(INPUT.read_text())

    if not records:
        raise ValueError("No evaluation records found")

    print("========== RECOVERY OPTIMIZATION ==========")

    print(f"Frames: {len(records)}")
    print(f"Warm repetitions: {REPEATS}")
    print(f"Matching IoU: {MATCH_THRESHOLD:.2f}")

    cold_times = {
        "exhaustive": [],
        "cached": [],
        "cascade": [],
    }

    warm_times = {
        "cached": [],
        "cascade": [],
    }

    totals = {
        "exhaustive": 0,
        "cached": 0,
        "cascade": 0,
        "matched": 0,
        "lost": 0,
        "additional": 0,
        "fast_matches": 0,
        "exhaustive_fallbacks": 0,
    }

    total_iou = 0.0

    for index, record in enumerate(records, 1):
        image = cv2.imread(record["source"])

        if image is None:
            raise FileNotFoundError(record["source"])

        existing = tuple(tuple(entity["bbox"]) for entity in record["hybrid"])

        exhaustive = PigFaceRecovery(SpriteAppearanceClassifier(registry))

        cached_classifier = CachedAppearanceClassifier(
            SpriteAppearanceClassifier(registry),
            max_entries=512,
        )

        cached = PigFaceRecovery(cached_classifier)

        cascade_classifier = CascadedFaceAppearanceClassifier(
            registry,
            min_score=0.74,
            min_margin=0.025,
        )

        cascade_cached = CachedAppearanceClassifier(
            cascade_classifier,
            max_entries=512,
        )

        cascade = PigFaceRecovery(cascade_cached)

        baseline, baseline_ms = measure(
            exhaustive,
            image,
            existing,
        )

        cached_result, cached_ms = measure(
            cached,
            image,
            existing,
        )

        cascade_result, cascade_ms = measure(
            cascade,
            image,
            existing,
        )

        cold_times["exhaustive"].append(baseline_ms)
        cold_times["cached"].append(cached_ms)
        cold_times["cascade"].append(cascade_ms)

        if cached_result != baseline:
            raise AssertionError(f"Cached exhaustive mismatch on frame {index}")

        cached_samples = []
        cascade_samples = []

        for _ in range(REPEATS):
            result, latency = measure(
                cached,
                image,
                existing,
            )

            if result != cached_result:
                raise AssertionError(f"Cached result instability on frame {index}")

            cached_samples.append(latency)

            result, latency = measure(
                cascade,
                image,
                existing,
            )

            if result != cascade_result:
                raise AssertionError(f"Cascade result instability on frame {index}")

            cascade_samples.append(latency)

        cached_warm = median(cached_samples)
        cascade_warm = median(cascade_samples)

        warm_times["cached"].extend(cached_samples)
        warm_times["cascade"].extend(cascade_samples)

        comparison = compare_entities(
            baseline,
            cascade_result,
        )

        stats = cascade_classifier.stats()

        totals["exhaustive"] += len(baseline)
        totals["cached"] += len(cached_result)
        totals["cascade"] += len(cascade_result)

        totals["matched"] += comparison["matched"]
        totals["lost"] += len(comparison["lost"])
        totals["additional"] += len(comparison["additional"])

        totals["fast_matches"] += stats.fast_matches
        totals["exhaustive_fallbacks"] += stats.exhaustive_fallbacks

        total_iou += comparison["mean_iou"] * comparison["matched"]

        source = Path(record["source"])

        print(f"\n========== FRAME {index:02d} ==========")

        print(f"Scene: {source.parent.name}")

        print(f"Exhaustive: {baseline_ms:.3f} ms entities={len(baseline)}")

        print(
            f"Cached:     {cached_ms:.3f} ms "
            f"warm={cached_warm:.3f} ms "
            f"entities={len(cached_result)} "
            f"equivalent={cached_result == baseline}"
        )

        print(
            f"Cascade:    {cascade_ms:.3f} ms "
            f"warm={cascade_warm:.3f} ms "
            f"entities={len(cascade_result)}"
        )

        print(f"Matched entities: {comparison['matched']}")

        print(f"Mean IoU: {comparison['mean_iou']:.4f}")

        print(f"Spatially equivalent: {comparison['equivalent']}")

        print(f"Lost entities: {comparison['lost']}")

        print(f"Additional entities: {comparison['additional']}")

        print(f"Fast matches: {stats.fast_matches}")

        print(f"Exhaustive fallbacks: {stats.exhaustive_fallbacks}")

        print(f"Fallback rate: {stats.fallback_rate:.2%}")

        print(
            "Exhaustive cache:",
            cached_classifier.recognition_cache_info(),
        )

        print(
            "Cascade cache:",
            cascade_cached.recognition_cache_info(),
        )

    print("\n========== PERFORMANCE SUMMARY ==========")

    exhaustive_median = median(cold_times["exhaustive"])

    for name, values in cold_times.items():
        result = median(values)

        speedup = exhaustive_median / result if result > 0 else 0.0

        print(f"{name:15s} cold median={result:.3f} ms speedup={speedup:.2f}x")

    for name, values in warm_times.items():
        result = median(values)

        print(f"{name:15s} warm median={result:.3f} ms")

    print("\n========== ENTITY SUMMARY ==========")

    for name in (
        "exhaustive",
        "cached",
        "cascade",
        "matched",
        "lost",
        "additional",
    ):
        print(f"{name:20s}: {totals[name]}")

    preservation = (
        totals["matched"] / totals["exhaustive"] if totals["exhaustive"] else 1.0
    )

    mean_iou = total_iou / totals["matched"] if totals["matched"] else 0.0

    print(f"Preservation rate: {preservation:.2%}")
    print(f"Mean matched IoU: {mean_iou:.4f}")

    print("\n========== CASCADE SUMMARY ==========")

    classifier_calls = totals["fast_matches"] + totals["exhaustive_fallbacks"]

    fallback_rate = (
        totals["exhaustive_fallbacks"] / classifier_calls if classifier_calls else 0.0
    )

    print(f"Classifier calls: {classifier_calls}")
    print(f"Fast matches: {totals['fast_matches']}")
    print(f"Exhaustive fallbacks: {totals['exhaustive_fallbacks']}")
    print(f"Fallback rate: {fallback_rate:.2%}")

    print("\n========== ACCEPTANCE CRITERIA ==========")

    checks = {
        "Cached equivalence": (totals["cached"] == totals["exhaustive"]),
        "Entity preservation": totals["lost"] == 0,
        "Cold latency under 50 ms": (median(cold_times["cascade"]) < 50.0),
        "Warm latency under 10 ms": (median(warm_times["cascade"]) < 10.0),
    }

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"{name:30s}: {status}")

    print("Independent accuracy: NOT VERIFIED")
    print("Execution policy: SHADOW ONLY")


if __name__ == "__main__":
    main()
