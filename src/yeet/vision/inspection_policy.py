from dataclasses import dataclass
from enum import StrEnum

from yeet.vision.detectors.entity_verification import (
    VerifiedEntity,
)


class InspectionReason(StrEnum):
    NO_PIGS = "no_pigs"
    LOW_CONFIDENCE = "low_confidence"
    SMALL_PIG = "small_pig"
    MISSING_TRACKED_PIG = "missing_tracked_pig"
    UNSTABLE_COUNTS = "unstable_counts"
    BUDGET_EXHAUSTED = "budget_exhausted"
    UNSAFE_STATE = "unsafe_state"
    NOT_REQUIRED = "not_required"


@dataclass(frozen=True, slots=True)
class InspectionPolicyConfig:
    min_confidence: float = 0.84
    small_pig_extent: int = 24
    max_inspections_per_turn: int = 2


@dataclass(frozen=True, slots=True)
class InspectionDecision:
    required: bool
    reason: InspectionReason
    targets: tuple[VerifiedEntity, ...] = ()


class InspectionPolicy:
    def __init__(
        self,
        config: InspectionPolicyConfig | None = None,
    ) -> None:
        self.config = config or InspectionPolicyConfig()

    def evaluate(
        self,
        pigs: tuple[VerifiedEntity, ...],
        *,
        playing: bool,
        settled: bool,
        bird_in_flight: bool = False,
        missing_tracked_pigs: int = 0,
        stable_counts: bool = True,
        inspections_used: int = 0,
    ) -> InspectionDecision:
        if not playing or not settled or bird_in_flight:
            return InspectionDecision(
                False,
                InspectionReason.UNSAFE_STATE,
            )

        if inspections_used >= self.config.max_inspections_per_turn:
            return InspectionDecision(
                False,
                InspectionReason.BUDGET_EXHAUSTED,
            )

        if not pigs:
            return InspectionDecision(
                True,
                InspectionReason.NO_PIGS,
            )

        if missing_tracked_pigs > 0:
            return InspectionDecision(
                True,
                InspectionReason.MISSING_TRACKED_PIG,
            )

        if not stable_counts:
            return InspectionDecision(
                True,
                InspectionReason.UNSTABLE_COUNTS,
            )

        uncertain = tuple(pig for pig in pigs if pig.score < self.config.min_confidence)

        if uncertain:
            return InspectionDecision(
                True,
                InspectionReason.LOW_CONFIDENCE,
                uncertain,
            )

        small = tuple(
            pig for pig in pigs if max(pig.bbox[2:]) <= self.config.small_pig_extent
        )

        if small:
            return InspectionDecision(
                True,
                InspectionReason.SMALL_PIG,
                small,
            )

        return InspectionDecision(
            False,
            InspectionReason.NOT_REQUIRED,
        )
