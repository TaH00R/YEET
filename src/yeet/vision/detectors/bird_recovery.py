from dataclasses import dataclass, replace

import numpy as np

from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
    universal_profiles,
)
from yeet.vision.detectors.contextual_birds import (
    BirdSearchConfig,
    ContextualBirdDetector,
)
from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
    bbox_iou,
    make_candidate,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)


@dataclass(frozen=True, slots=True)
class BirdRecoveryConfig:
    duplicate_iou: float = 0.30
    min_area_factor: float = 0.50
    max_candidates: int = 48

    def __post_init__(self):
        if not 0 <= self.duplicate_iou <= 1:
            raise ValueError("Invalid duplicate threshold")

        if not 0 < self.min_area_factor <= 1:
            raise ValueError("Invalid area factor")

        if self.max_candidates <= 0:
            raise ValueError("Invalid candidate budget")


@dataclass(frozen=True, slots=True)
class BirdRecoveryResult:
    candidates: tuple[EntityCandidate, ...]
    recovered_count: int
    duplicate_count: int
    budget_dropped: int


class BirdCandidateRecovery:
    def __init__(
        self,
        config: BirdRecoveryConfig | None = None,
    ):
        self.config = config or BirdRecoveryConfig()

        profiles = tuple(
            replace(
                profile,
                constraints=replace(
                    profile.constraints,
                    min_area=max(
                        8,
                        int(profile.constraints.min_area * self.config.min_area_factor),
                    ),
                    min_circularity=0.10,
                    min_solidity=0.35,
                    min_fill=0.15,
                ),
                opening_size=3,
            )
            for profile in universal_profiles()
        )

        self.detector = ContextualBirdDetector(
            BirdDetector(
                BirdDetectorConfig(
                    profiles=profiles,
                )
            ),
            BirdSearchConfig(
                min_slingshot_score=0.0,
            ),
        )

    def recover(
        self,
        hsv: np.ndarray,
        slingshot: SlingshotDetection | None,
        existing: tuple[EntityCandidate, ...],
    ) -> BirdRecoveryResult:
        if slingshot is None:
            return BirdRecoveryResult(
                candidates=existing,
                recovered_count=0,
                duplicate_count=0,
                budget_dropped=0,
            )

        detected = self.detector.detect_hsv(
            hsv,
            slingshot,
        )

        retained = list(existing)

        recovered = 0
        duplicates = 0
        dropped = 0

        candidates = sorted(
            (make_candidate(detection) for detection in detected.detections),
            key=lambda item: (
                -item.score,
                item.kind,
                item.bbox,
            ),
        )

        for candidate in candidates:
            duplicate = any(
                bbox_iou(
                    candidate.bbox,
                    previous.bbox,
                )
                >= self.config.duplicate_iou
                for previous in retained
            )

            if duplicate:
                duplicates += 1
                continue

            if recovered >= self.config.max_candidates:
                dropped += 1
                continue

            retained.append(candidate)
            recovered += 1

        return BirdRecoveryResult(
            candidates=tuple(retained),
            recovered_count=recovered,
            duplicate_count=duplicates,
            budget_dropped=dropped,
        )
