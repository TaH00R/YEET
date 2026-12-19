from dataclasses import dataclass
from math import isfinite
from threading import RLock
from time import monotonic

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class SceneTerrainCacheConfig:
    signature_width: int = 320
    signature_height: int = 180
    terrain_start: float = 0.60
    global_threshold: float = 0.015
    terrain_threshold: float = 0.008
    changed_pixel_threshold: float = 0.025
    pixel_difference: int = 16
    max_reuses: int = 12
    max_age: float = 1.0

    def __post_init__(self):
        if self.signature_width <= 0 or self.signature_height <= 0:
            raise ValueError("Invalid signature dimensions")

        for value in (
            self.terrain_start,
            self.global_threshold,
            self.terrain_threshold,
            self.changed_pixel_threshold,
        ):
            if not isfinite(value) or not 0 < value < 1:
                raise ValueError("Invalid scene threshold")

        if not 0 < self.pixel_difference <= 255:
            raise ValueError("Invalid pixel difference")

        if self.max_reuses <= 0:
            raise ValueError("Invalid reuse limit")

        if not isfinite(self.max_age) or self.max_age <= 0:
            raise ValueError("Invalid cache lifetime")


@dataclass(frozen=True, slots=True)
class SceneTerrainCacheStats:
    hits: int
    misses: int
    invalidations: int
    last_reason: str

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses

        return self.hits / total if total else 0.0


class SceneAwareTerrainSegmenter:
    def __init__(
        self,
        segmenter,
        config: SceneTerrainCacheConfig | None = None,
    ):
        self.segmenter = segmenter
        self.config = config or SceneTerrainCacheConfig()

        self._reference = None
        self._mask = None
        self._shape = None
        self._result = None
        self._timestamp = 0.0
        self._reuses = 0

        self._hits = 0
        self._misses = 0
        self._invalidations = 0
        self._last_reason = "empty"

        self._lock = RLock()

    def _signature(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        return cv2.resize(
            image,
            (
                self.config.signature_width,
                self.config.signature_height,
            ),
            interpolation=cv2.INTER_AREA,
        )

    def _same_mask(
        self,
        exclusion_mask,
    ) -> bool:
        if self._mask is None:
            return exclusion_mask is None

        if exclusion_mask is None:
            return False

        return np.array_equal(
            self._mask,
            exclusion_mask,
        )

    def _reuse_reason(
        self,
        image,
        signature,
        exclusion_mask,
        timestamp,
    ) -> str:
        if self._reference is None or self._result is None:
            return "empty"

        if image.shape != self._shape:
            return "frame_shape_changed"

        if not self._same_mask(exclusion_mask):
            return "exclusion_changed"

        if timestamp - self._timestamp >= self.config.max_age:
            return "expired"

        if self._reuses >= self.config.max_reuses:
            return "reuse_limit"

        difference = cv2.absdiff(
            signature,
            self._reference,
        )

        global_difference = float(difference.mean()) / 255.0

        if global_difference > self.config.global_threshold:
            return "scene_changed"

        terrain_y = int(signature.shape[0] * self.config.terrain_start)

        terrain_difference = difference[terrain_y:]

        terrain_mean = float(terrain_difference.mean()) / 255.0

        if terrain_mean > self.config.terrain_threshold:
            return "terrain_changed"

        changed = (
            np.max(
                terrain_difference,
                axis=2,
            )
            >= self.config.pixel_difference
        )

        changed_fraction = float(changed.mean())

        if changed_fraction > self.config.changed_pixel_threshold:
            return "terrain_pixels_changed"

        return "hit"

    def reconstruct(
        self,
        image: np.ndarray,
        exclusion_mask: np.ndarray | None = None,
    ):
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or image.size == 0
        ):
            raise ValueError("Expected a nonempty uint8 image")

        with self._lock:
            timestamp = monotonic()

            signature = self._signature(image)

            reason = self._reuse_reason(
                image,
                signature,
                exclusion_mask,
                timestamp,
            )

            self._last_reason = reason

            if reason == "hit":
                self._hits += 1
                self._reuses += 1

                return self._result

            self._misses += 1

            result = self.segmenter.reconstruct(
                image,
                exclusion_mask=exclusion_mask,
            )

            if result.diagnostics.reliable:
                self._reference = signature

                self._mask = (
                    exclusion_mask.copy() if exclusion_mask is not None else None
                )

                self._shape = image.shape
                self._result = result
                self._timestamp = monotonic()
                self._reuses = 0

            else:
                self._clear()
                self._last_reason = "unreliable"

            return result

    def _clear(self):
        self._reference = None
        self._mask = None
        self._shape = None
        self._result = None
        self._timestamp = 0.0
        self._reuses = 0

    def invalidate(self):
        with self._lock:
            self._clear()

            self._invalidations += 1
            self._last_reason = "invalidated"

    def cache_info(
        self,
    ) -> SceneTerrainCacheStats:
        with self._lock:
            return SceneTerrainCacheStats(
                hits=self._hits,
                misses=self._misses,
                invalidations=self._invalidations,
                last_reason=self._last_reason,
            )
