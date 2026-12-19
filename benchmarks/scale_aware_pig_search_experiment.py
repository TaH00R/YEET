import argparse
from itertools import permutations
from pathlib import Path
from statistics import median

import cv2

from yeet.vision.detectors.cached_appearance import CachedAppearanceClassifier
from yeet.vision.detectors.contextual_verification import ContextualVerificationPolicy
from yeet.vision.detectors.entity_verification import EntityVerifier
from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceClassifier,
    ShortlistConfig,
)
from yeet.vision.detectors.pig_templates import box_iou
from yeet.vision.detectors.sprite_pigs import SpritePigConfig, SpritePigDetector
from yeet.vision.detectors.sprite_search_bands import view_search_sizes
from yeet.vision.inspection_perception import InspectionPigPerception
from yeet.vision.sprite_registry import SpriteRegistry

SIZES = (16, 20, 24, 28, 32, 36, 44, 56, 72, 96)

SCENES = (
    ("restored", 1.0, ((1311, 839, 24, 24), (1341, 839, 24, 24))),
    ("zoomed", 1.444736, ((1828, 736, 32, 32), (1871, 735, 32, 32))),
    ("panned", 1.444781, ((1043, 734, 32, 32), (1087, 733, 32, 32))),
)


class BenchmarkDetector(SpritePigDetector):
    def __init__(self, registry, config, *, minimum_extent, reference):
        super().__init__(registry, config)
        self.minimum_extent = minimum_extent
        self.reference = reference

    def detect_regions(self, hsv, regions, *, min_extent=None):
        extent = self.minimum_extent if min_extent is None else min_extent
        if self.reference:
            return self.detect_regions_reference(hsv, regions, min_extent=extent)
        return super().detect_regions(hsv, regions, min_extent=extent)


def make_perception(registry, *, sizes, minimum_extent, reference):
    classifier = CachedAppearanceClassifier(
        OptimizedAppearanceClassifier(
            registry,
            shortlist_config=ShortlistConfig(species_limit=2, templates_per_species=2),
        )
    )
    verifier = EntityVerifier(classifier, policy=ContextualVerificationPolicy())
    detector = BenchmarkDetector(
        registry,
        SpritePigConfig(sizes=sizes, min_score=0.82),
        minimum_extent=minimum_extent,
        reference=reference,
    )
    perception = InspectionPigPerception(verifier, sprite_detector=detector)
    return perception, detector


def localization_score(actual, expected):
    if len(actual) != len(expected):
        return 0.0

    return max(
        min(box_iou(a, b) for a, b in zip(permutation, expected, strict=True))
        for permutation in permutations(actual)
    )


def evaluate(image, expected, methods, iterations):
    measurements = {name: [] for name in methods}
    valid = dict.fromkeys(methods, True)
    boxes = {}
    results = {}

    for iteration in range(iterations):
        ordered = tuple(methods) if iteration % 2 == 0 else tuple(reversed(methods))
        for name in ordered:
            perception, detector = methods[name]
            pigs = perception.detect(image)
            found = tuple(pig.bbox for pig in pigs)
            score = localization_score(found, expected)
            valid[name] &= score >= 0.50

            stats = perception.last_stats
            search = detector.last_result
            measurements[name].append((stats.sprite_ms, stats.total_ms))
            boxes[name] = found
            results[name] = search

    medians = {}
    for name in methods:
        search = results[name]
        times = measurements[name]
        sprite_ms = median(item[0] for item in times)
        total_ms = median(item[1] for item in times)
        medians[name] = sprite_ms

        print(f"\n{name}")
        print(f"Verified: {len(boxes[name])} | Boxes: {boxes[name]}")
        print(f"Regression: {valid[name]}")
        print(f"Minimum matched IoU: {localization_score(boxes[name], expected):.4f}")
        print(f"Logical template searches: {search.templates_searched}")
        print(f"Actual response evaluations: {search.response_evaluations}")
        print(f"Response cells evaluated: {search.response_cells:,}")
        print(f"Raw sprite matches: {search.count}")
        print(f"Sprite median: {sprite_ms:.3f} ms")
        print(f"Total median: {total_ms:.3f} ms")

    if medians["shared"] > 0:
        print(f"Sprite speedup: {medians['reference'] / medians['shared']:.2f}x")

    reference_calls = results["reference"].response_evaluations
    shared_calls = results["shared"].response_evaluations
    if reference_calls:
        print(f"Response evaluations removed: {1 - shared_calls / reference_calls:.2%}")

    return all(valid.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--directory", type=Path, default=Path("data/debug/camera_diagnostic")
    )
    parser.add_argument(
        "--sprites", type=Path, default=Path("data/assets/game_sprites")
    )
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("--iterations must be positive")

    registry = SpriteRegistry(args.sprites)
    passes = 0
    for name, scale, expected in SCENES:
        path = args.directory / f"{name}.png"
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        if image.shape[:2] != (1080, 1920):
            raise ValueError("Expected original 1920x1080 camera diagnostic frames")

        bank = (
            tuple(size for size in SIZES if size != 32) if name == "restored" else SIZES
        )
        sizes = view_search_sizes(bank, overview_min_extent=24, view_scale=scale)
        print(f"\n========== {name.upper()} ==========")
        print(f"Camera scale: {scale:.6f}")
        print(f"Template sizes: {sizes}")
        methods = {
            label: make_perception(
                registry,
                sizes=bank,
                minimum_extent=sizes[0],
                reference=reference,
            )
            for label, reference in (("reference", True), ("shared", False))
        }
        passes += evaluate(image, expected, methods, args.iterations)

    print(f"\nRegressions: {passes}/{len(SCENES)}")
    if passes != len(SCENES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
