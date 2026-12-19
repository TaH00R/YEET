from dataclasses import dataclass

import numpy as np

from yeet.vision.detectors.hybrid_pigs import (
    HybridPigDetector,
)
from yeet.vision.detectors.pigs import (
    PigDetectionResult,
    PigDetector,
)


@dataclass(frozen=True, slots=True)
class CandidatePigConfig:
    recover_empty: bool = True


class CandidatePigDetector:
    def __init__(
        self,
        baseline: PigDetector | None = None,
        recovery: HybridPigDetector | None = None,
        config: CandidatePigConfig | None = None,
    ):
        self.baseline = baseline or PigDetector()

        self.recovery = recovery

        self.config = config or CandidatePigConfig()

    def detect_hsv(
        self,
        hsv: np.ndarray,
        *,
        force_recovery: bool = False,
    ) -> PigDetectionResult:
        baseline = self.baseline.detect_hsv(hsv)

        should_recover = force_recovery or (
            self.config.recover_empty and baseline.count == 0
        )

        if should_recover and self.recovery is not None:
            return self.recovery.detect_hsv(hsv)

        return baseline
