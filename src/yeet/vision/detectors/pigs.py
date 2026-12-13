from dataclasses import dataclass, field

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
from yeet.vision.segmentation import (
    HSVRange,
    threshold_hsv,
)


@dataclass(frozen=True, slots=True)
class PigDetectorConfig:
    colors: HSVRange = field(
        default_factory=lambda: HSVRange(
            hue_min=35,
            hue_max=85,
            saturation_min=80,
            value_min=70,
        )
    )

    constraints: ShapeConstraints = field(default_factory=ShapeConstraints)

    opening_size: int = 5
    closing_size: int = 3


@dataclass(frozen=True, slots=True)
class PigDetectionResult:
    detections: tuple[Detection, ...]
    raw_mask: np.ndarray
    cleaned_mask: np.ndarray
    total_components: int
    geometry_candidates: int

    @property
    def count(self) -> int:
        return len(self.detections)


class PigDetector:
    def __init__(
        self,
        config: PigDetectorConfig | None = None,
    ) -> None:
        self.config = config if config is not None else PigDetectorConfig()

        self.opening_kernel = make_kernel(self.config.opening_size)

        self.closing_kernel = make_kernel(self.config.closing_size)

    def detect(
        self,
        image: np.ndarray,
    ) -> PigDetectionResult:
        hsv = bgr_to_hsv_opencv(image)

        return self.detect_hsv(hsv)

    def detect_hsv(
        self,
        hsv: np.ndarray,
    ) -> PigDetectionResult:
        raw_mask = threshold_hsv(
            hsv,
            self.config.colors,
        )

        opened = morphology(
            raw_mask,
            self.opening_kernel,
            MorphOperation.OPEN,
        )

        cleaned = morphology(
            opened,
            self.closing_kernel,
            MorphOperation.CLOSE,
        )

        components = connected_components(cleaned)

        detections = []
        candidates = 0

        for component in components.components:
            if not self.config.constraints.accepts_component(component):
                continue

            candidates += 1

            features = extract_features(
                components,
                component,
            )

            if not self.config.constraints.accepts(features):
                continue

            detections.append(
                Detection(
                    kind="pig",
                    features=features,
                    score=shape_score(features),
                )
            )

        detections.sort(
            key=lambda detection: detection.center,
        )

        return PigDetectionResult(
            detections=tuple(detections),
            raw_mask=raw_mask,
            cleaned_mask=cleaned,
            total_components=components.count,
            geometry_candidates=candidates,
        )
