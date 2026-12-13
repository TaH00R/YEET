from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.components import connected_components
from yeet.vision.detectors.base import (
    Detection,
    ShapeConstraints,
    shape_score,
)
from yeet.vision.features import extract_features
from yeet.vision.morphology import (
    MorphOperation,
    make_kernel,
    morphology,
)
from yeet.vision.segmentation import HSVRange, threshold_hsv


class BirdType(StrEnum):
    RED = "red"
    YELLOW = "yellow"
    BLUE = "blue"
    BLACK = "black"
    WHITE = "white"
    GREEN = "green"
    TERENCE = "terence"
    ORANGE = "orange"
    PINK = "pink"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class BirdProfile:
    kind: BirdType
    colors: HSVRange
    constraints: ShapeConstraints
    opening_size: int = 5
    closing_size: int = 3


def red_profile() -> BirdProfile:
    return BirdProfile(
        kind=BirdType.RED,
        colors=HSVRange(
            hue_min=170,
            hue_max=10,
            saturation_min=100,
            value_min=70,
        ),
        constraints=ShapeConstraints(
            min_area=60,
            max_area=3000,
            min_aspect=0.50,
            max_aspect=1.80,
            min_fill=0.30,
            min_circularity=0.30,
            min_solidity=0.55,
        ),
    )


@dataclass(frozen=True, slots=True)
class BirdDetectorConfig:
    profiles: tuple[BirdProfile, ...] = field(default_factory=lambda: (red_profile(),))
    duplicate_iou: float = 0.5

    def __post_init__(self) -> None:
        if not self.profiles:
            raise ValueError("At least one profile is required")

        kinds = [profile.kind for profile in self.profiles]

        if len(set(kinds)) != len(kinds):
            raise ValueError("Duplicate bird profiles")

        if not 0 < self.duplicate_iou <= 1:
            raise ValueError("Invalid IoU threshold")


@dataclass(frozen=True, slots=True)
class BirdDetectionResult:
    detections: tuple[Detection, ...]
    raw_masks: dict[BirdType, np.ndarray]
    cleaned_masks: dict[BirdType, np.ndarray]
    total_components: int
    geometry_candidates: int

    @property
    def count(self) -> int:
        return len(self.detections)


def bbox_iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second

    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)

    intersection = max(0, right - left) * max(0, bottom - top)

    union = aw * ah + bw * bh - intersection

    return intersection / union if union > 0 else 0.0


def suppress_duplicates(
    detections: list[Detection],
    threshold: float,
) -> tuple[Detection, ...]:
    ordered = sorted(
        detections,
        key=lambda item: item.score,
        reverse=True,
    )

    selected = []

    for detection in ordered:
        overlaps = any(
            bbox_iou(detection.bbox, existing.bbox) >= threshold
            for existing in selected
        )

        if not overlaps:
            selected.append(detection)

    return tuple(sorted(selected, key=lambda item: item.center))


class BirdDetector:
    def __init__(
        self,
        config: BirdDetectorConfig | None = None,
    ) -> None:
        self.config = config if config is not None else BirdDetectorConfig()

        self.kernels = {
            profile.kind: (
                make_kernel(profile.opening_size),
                make_kernel(profile.closing_size),
            )
            for profile in self.config.profiles
        }

    def detect(
        self,
        image: np.ndarray,
    ) -> BirdDetectionResult:
        return self.detect_hsv(bgr_to_hsv_opencv(image))

    def detect_hsv(
        self,
        hsv: np.ndarray,
    ) -> BirdDetectionResult:
        detections = []
        raw_masks = {}
        cleaned_masks = {}

        total_components = 0
        geometry_candidates = 0

        for profile in self.config.profiles:
            opening_kernel, closing_kernel = self.kernels[profile.kind]

            raw = threshold_hsv(hsv, profile.colors)

            opened = morphology(
                raw,
                opening_kernel,
                MorphOperation.OPEN,
            )

            cleaned = morphology(
                opened,
                closing_kernel,
                MorphOperation.CLOSE,
            )

            raw_masks[profile.kind] = raw
            cleaned_masks[profile.kind] = cleaned

            result = connected_components(cleaned)

            total_components += result.count

            for component in result.components:
                if not profile.constraints.accepts_component(component):
                    continue

                geometry_candidates += 1

                features = extract_features(
                    result,
                    component,
                )

                if not profile.constraints.accepts(features):
                    continue

                detections.append(
                    Detection(
                        kind=profile.kind.value,
                        features=features,
                        score=shape_score(features),
                    )
                )

        selected = suppress_duplicates(
            detections,
            self.config.duplicate_iou,
        )

        return BirdDetectionResult(
            detections=selected,
            raw_masks=raw_masks,
            cleaned_masks=cleaned_masks,
            total_components=total_components,
            geometry_candidates=geometry_candidates,
        )
