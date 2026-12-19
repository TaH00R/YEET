from dataclasses import dataclass, replace

import numpy as np

from yeet.vision.detectors.bird_recovery import (
    BirdCandidateRecovery,
    BirdRecoveryConfig,
    BirdRecoveryResult,
)
from yeet.vision.detectors.contextual_birds import (
    BirdSearchConfig,
    ContextualBirdDetector,
)
from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
    bbox_iou,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)


@dataclass(frozen=True, slots=True)
class BidirectionalBirdConfig:
    backward_extent: float = 2.0
    forward_extent: float = 4.0
    upward_extent: float = 0.8
    downward_extent: float = 1.6
    duplicate_iou: float = 0.30
    max_candidates: int = 48


class BidirectionalBirdRecovery:
    def __init__(
        self,
        config: BidirectionalBirdConfig | None = None,
    ):
        self.config = config or BidirectionalBirdConfig()

        self.recovery = BirdCandidateRecovery(
            BirdRecoveryConfig(
                duplicate_iou=self.config.duplicate_iou,
                max_candidates=self.config.max_candidates,
            )
        )

        search = BirdSearchConfig(
            backward_extent=self.config.backward_extent,
            forward_extent=self.config.forward_extent,
            upward_extent=self.config.upward_extent,
            downward_extent=self.config.downward_extent,
            min_slingshot_score=0.0,
            queue_direction=1,
        )

        detector = self.recovery.detector.detector

        self.right = ContextualBirdDetector(
            detector,
            search,
        )

        self.left = ContextualBirdDetector(
            detector,
            replace(
                search,
                queue_direction=-1,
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

        original = self.recovery.detector

        try:
            self.recovery.detector = self.right

            right = self.recovery.recover(
                hsv,
                slingshot,
                existing,
            )

            self.recovery.detector = self.left

            left = self.recovery.recover(
                hsv,
                slingshot,
                right.candidates,
            )

        finally:
            self.recovery.detector = original

        retained = list(existing)

        duplicates = right.duplicate_count + left.duplicate_count

        dropped = right.budget_dropped + left.budget_dropped

        for candidate in left.candidates[len(existing) :]:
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

            if len(retained) - len(existing) >= self.config.max_candidates:
                dropped += 1
                continue

            retained.append(candidate)

        return BirdRecoveryResult(
            candidates=tuple(retained),
            recovered_count=len(retained) - len(existing),
            duplicate_count=duplicates,
            budget_dropped=dropped,
        )
