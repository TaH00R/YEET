from dataclasses import dataclass, replace
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.bird_association import (
    BirdComponentAssociator,
)
from yeet.vision.detectors.bird_recovery import (
    BirdCandidateRecovery,
)
from yeet.vision.detectors.contextual_birds import (
    ContextualBirdDetector,
)
from yeet.vision.detectors.entity_reconciliation import (
    EntityReconciler,
)
from yeet.vision.detectors.entity_verification import (
    EntityVerificationResult,
    EntityVerifier,
    make_candidate,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)


@dataclass(frozen=True, slots=True)
class EntityPerceptionTimings:
    conversion_ms: float
    birds_ms: float
    pigs_ms: float
    association_ms: float
    verification_ms: float
    total_ms: float
    terrain_ms: float = 0.0
    recovery_ms: float = 0.0
    reconciliation_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class EntityPerceptionResult:
    verification: EntityVerificationResult
    raw_bird_count: int
    associated_bird_count: int
    raw_pig_count: int
    bird_region_fraction: float
    used_fallback: bool
    timings: EntityPerceptionTimings
    recovered_candidates: int = 0
    terrain_reliable: bool = False
    suppressed_fragments: int = 0
    reconciliation_comparisons: int = 0

    @property
    def birds(self):
        return self.verification.birds

    @property
    def pigs(self):
        return self.verification.pigs

    @property
    def bird_count(self) -> int:
        return self.verification.bird_count

    @property
    def pig_count(self) -> int:
        return self.verification.pig_count

    @property
    def loaded_bird(self):
        return next(
            (bird for bird in self.birds if bird.context == "loaded"),
            None,
        )


class EntityPerceptionEngine:
    def __init__(
        self,
        bird_detector: ContextualBirdDetector,
        pig_detector,
        verifier: EntityVerifier,
        associator: BirdComponentAssociator | None = None,
        recovery: BirdCandidateRecovery | None = None,
        terrain_segmenter=None,
    ):
        self.bird_detector = bird_detector
        self.pig_detector = pig_detector
        self.verifier = verifier
        self.reconciler = EntityReconciler()

        self.associator = associator or BirdComponentAssociator()

        self.recovery = recovery
        self.terrain_segmenter = terrain_segmenter

    def analyze(
        self,
        image: np.ndarray,
        slingshot: SlingshotDetection | None,
        *,
        terrain_mask: np.ndarray | None = None,
        recover_birds: bool = True,
    ) -> EntityPerceptionResult:
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
        ):
            raise ValueError("Expected nonempty uint8 BGR image")

        start = perf_counter_ns()

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV,
        )

        converted = perf_counter_ns()

        birds = self.bird_detector.detect_hsv(
            hsv,
            slingshot,
        )

        birds_finished = perf_counter_ns()

        pigs = self.pig_detector.detect_hsv(hsv)

        pigs_finished = perf_counter_ns()

        associated = self.associator.associate(birds.detections)

        bird_candidates = tuple(
            make_candidate(detection) for detection in associated.detections
        )

        associated_finished = perf_counter_ns()

        recovered_count = 0

        if self.recovery is not None and recover_birds:
            recovered = self.recovery.recover(
                hsv,
                slingshot,
                bird_candidates,
            )

            bird_candidates = recovered.candidates
            recovered_count = recovered.recovered_count

        recovery_finished = perf_counter_ns()

        terrain_reliable = terrain_mask is not None

        if terrain_mask is None and self.terrain_segmenter is not None:
            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB,
            )

            terrain_result = self.terrain_segmenter.reconstruct(rgb)

            terrain_reliable = terrain_result.diagnostics.reliable

            if terrain_reliable:
                terrain_mask = terrain_result.terrain.mask

        terrain_finished = perf_counter_ns()

        candidates = (
            *bird_candidates,
            *(make_candidate(detection) for detection in pigs.detections),
        )

        verification = self.verifier.verify(
            image,
            candidates,
            slingshot=slingshot,
            terrain_mask=terrain_mask,
        )

        verification_finished = perf_counter_ns()

        reconciled = self.reconciler.reconcile(verification.entities)

        verification = replace(
            verification,
            entities=reconciled.entities,
            entity_duplicates=(
                verification.entity_duplicates + reconciled.removed_count
            ),
        )

        finished = perf_counter_ns()

        timings = EntityPerceptionTimings(
            conversion_ms=(converted - start) / 1e6,
            birds_ms=(birds_finished - converted) / 1e6,
            pigs_ms=(pigs_finished - birds_finished) / 1e6,
            association_ms=(associated_finished - pigs_finished) / 1e6,
            recovery_ms=(recovery_finished - associated_finished) / 1e6,
            terrain_ms=(terrain_finished - recovery_finished) / 1e6,
            verification_ms=(verification_finished - terrain_finished) / 1e6,
            reconciliation_ms=(finished - verification_finished) / 1e6,
            total_ms=(finished - start) / 1e6,
        )

        return EntityPerceptionResult(
            verification=verification,
            raw_bird_count=birds.count,
            associated_bird_count=associated.count,
            raw_pig_count=pigs.count,
            bird_region_fraction=birds.processed_fraction,
            used_fallback=birds.used_fallback,
            timings=timings,
            recovered_candidates=recovered_count,
            terrain_reliable=terrain_reliable,
            suppressed_fragments=reconciled.removed_count,
            reconciliation_comparisons=reconciled.comparisons,
        )
