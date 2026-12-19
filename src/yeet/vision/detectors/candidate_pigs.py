from dataclasses import dataclass, replace
from hashlib import blake2b

import numpy as np

from yeet.vision.detectors.base import ShapeConstraints
from yeet.vision.detectors.hybrid_pigs import (
    HybridPigDetector,
    merge_detections,
)
from yeet.vision.detectors.pigs import (
    PigDetectionResult,
    PigDetector,
    PigDetectorConfig,
)
from yeet.vision.detectors.sprite_pigs import (
    SpritePigDetector,
)
from yeet.vision.segmentation import HSVRange


@dataclass(frozen=True, slots=True)
class CandidatePigConfig:
    recover_empty: bool = True
    relaxed_enabled: bool = False
    cache_enabled: bool = True
    max_relaxed_candidates: int = 48
    sprite_recovery_enabled: bool = True

    def __post_init__(self):
        if self.max_relaxed_candidates <= 0:
            raise ValueError("Invalid relaxed candidate budget")


@dataclass(frozen=True, slots=True)
class PigRecoveryCacheStats:
    hits: int
    misses: int
    relaxed_candidates: int
    fallback_calls: int
    sprite_calls: int = 0
    sprite_candidates: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses

        return self.hits / total if total else 0.0


def relaxed_pig_config() -> PigDetectorConfig:
    return PigDetectorConfig(
        colors=HSVRange(
            hue_min=30,
            hue_max=90,
            saturation_min=50,
            value_min=45,
        ),
        constraints=ShapeConstraints(
            min_area=24,
            max_area=15000,
            min_aspect=0.30,
            max_aspect=2.50,
            min_fill=0.20,
            min_circularity=0.12,
            min_solidity=0.35,
        ),
        opening_size=3,
        closing_size=3,
    )


class CandidatePigDetector:
    def __init__(
        self,
        baseline: PigDetector | None = None,
        recovery: HybridPigDetector | None = None,
        config: CandidatePigConfig | None = None,
        sprite_detector: SpritePigDetector | None = None,
    ):
        self.baseline = baseline or PigDetector()
        self.recovery = recovery
        self.config = config or CandidatePigConfig()
        self.sprite_detector = sprite_detector

        self.relaxed = PigDetector(relaxed_pig_config())

        self._cache_key = None
        self._cache_result = None

        self._hits = 0
        self._misses = 0
        self._relaxed_candidates = 0
        self._fallback_calls = 0
        self._sprite_calls = 0
        self._sprite_candidates = 0

    @staticmethod
    def _signature(
        hsv: np.ndarray,
        force_recovery: bool,
    ):
        contiguous = np.ascontiguousarray(hsv)

        digest = blake2b(
            memoryview(contiguous).cast("B"),
            digest_size=16,
        ).digest()

        return (
            hsv.shape,
            hsv.dtype.str,
            force_recovery,
            digest,
        )

    def _detect_uncached(
        self,
        hsv: np.ndarray,
        *,
        force_recovery: bool,
    ) -> PigDetectionResult:
        baseline = self.baseline.detect_hsv(hsv)

        result = baseline

        should_recover = force_recovery or (
            self.config.recover_empty and baseline.count == 0
        )

        if should_recover and self.recovery is not None:
            self._fallback_calls += 1
            result = self.recovery.detect_hsv(hsv)

        if (
            self.sprite_detector is not None
            and self.config.sprite_recovery_enabled
            and should_recover
        ):
            self._sprite_calls += 1

            sprite_candidates = self.sprite_detector.detect_hsv(hsv)

            self._sprite_candidates += len(sprite_candidates)

            result = replace(
                result,
                detections=merge_detections(
                    result.detections,
                    sprite_candidates,
                ),
            )

        if self.config.relaxed_enabled:
            relaxed = self.relaxed.detect_hsv(hsv)

            candidates = tuple(
                sorted(
                    relaxed.detections,
                    key=lambda detection: (
                        -detection.score,
                        -detection.area,
                        detection.bbox,
                    ),
                )[: self.config.max_relaxed_candidates]
            )

            detections = merge_detections(
                result.detections,
                candidates,
            )

            self._relaxed_candidates += len(detections) - result.count

            result = replace(
                result,
                detections=detections,
            )

        return result

    def detect_hsv(
        self,
        hsv: np.ndarray,
        *,
        force_recovery: bool = False,
    ) -> PigDetectionResult:
        if not self.config.cache_enabled:
            self._misses += 1

            return self._detect_uncached(
                hsv,
                force_recovery=force_recovery,
            )

        key = self._signature(
            hsv,
            force_recovery,
        )

        if key == self._cache_key and self._cache_result is not None:
            self._hits += 1

            return self._cache_result

        self._misses += 1

        result = self._detect_uncached(
            hsv,
            force_recovery=force_recovery,
        )

        self._cache_key = key
        self._cache_result = result

        return result

    def invalidate(self):
        self._cache_key = None
        self._cache_result = None

    def cache_info(self) -> PigRecoveryCacheStats:
        return PigRecoveryCacheStats(
            hits=self._hits,
            misses=self._misses,
            relaxed_candidates=self._relaxed_candidates,
            fallback_calls=self._fallback_calls,
            sprite_calls=self._sprite_calls,
            sprite_candidates=self._sprite_candidates,
        )
