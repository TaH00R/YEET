from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

import cv2
import numpy as np

from yeet.vision.detectors.slingshot import SlingshotDetection


class CacheReason(StrEnum):
    EMPTY = "empty"
    HIT = "hit"
    CONTEXT_CHANGED = "context_changed"
    FRAME_SIZE_CHANGED = "frame_size_changed"
    GLOBAL_CHANGE = "global_change"
    LOCAL_CHANGE = "local_change"
    EXPIRED = "expired"
    REUSE_LIMIT = "reuse_limit"
    TIME_REVERSED = "time_reversed"


@dataclass(frozen=True, slots=True)
class SlingshotCacheConfig:
    signature_width: int = 160
    signature_height: int = 90
    global_threshold: float = 0.025
    local_threshold: float = 0.035
    max_reuses: int = 30
    max_age: float = 1.0

    def __post_init__(self) -> None:
        for dimension in (
            self.signature_width,
            self.signature_height,
        ):
            if type(dimension) is not int or dimension <= 0:
                raise ValueError("Invalid signature dimensions")

        for threshold in (
            self.global_threshold,
            self.local_threshold,
        ):
            if not isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Invalid difference threshold")

        if type(self.max_reuses) is not int or self.max_reuses < 0:
            raise ValueError("Invalid maximum reuses")

        if not isfinite(self.max_age) or self.max_age <= 0:
            raise ValueError("Invalid maximum cache age")


@dataclass(frozen=True, slots=True)
class CacheDecision:
    detection: SlingshotDetection | None
    reason: CacheReason
    global_difference: float | None = None
    local_difference: float | None = None

    @property
    def hit(self) -> bool:
        return self.detection is not None


@dataclass(frozen=True, slots=True)
class CacheStats:
    hits: int
    misses: int
    stores: int
    invalidations: int

    @property
    def requests(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        if self.requests == 0:
            return 0.0

        return self.hits / self.requests


@dataclass(slots=True)
class CacheEntry:
    detection: SlingshotDetection
    frame_shape: tuple[int, ...]
    context: str
    timestamp: float
    global_signature: np.ndarray
    local_signature: np.ndarray
    reuses: int = 0


def validate_frame(image: np.ndarray) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):
        raise ValueError("Expected a nonempty uint8 BGR image")


def validate_timestamp(timestamp: float) -> None:
    if not isfinite(timestamp) or timestamp < 0:
        raise ValueError("Invalid timestamp")


def normalized_mad(
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    if first.shape != second.shape:
        raise ValueError("Signature dimensions differ")

    if first.size == 0:
        raise ValueError("Empty signature")

    if first.dtype != np.uint8 or second.dtype != np.uint8:
        raise ValueError("Expected uint8 signatures")

    difference = cv2.absdiff(first, second)

    return float(difference.mean() / 255.0)


class SlingshotCache:
    def __init__(
        self,
        config: SlingshotCacheConfig | None = None,
    ) -> None:
        self.config = config if config is not None else SlingshotCacheConfig()

        self._entry: CacheEntry | None = None
        self._hits = 0
        self._misses = 0
        self._stores = 0
        self._invalidations = 0

    @property
    def stats(self) -> CacheStats:
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            stores=self._stores,
            invalidations=self._invalidations,
        )

    @property
    def populated(self) -> bool:
        return self._entry is not None

    def invalidate(self) -> None:
        if self._entry is not None:
            self._invalidations += 1

        self._entry = None

    def reset(self) -> None:
        self._entry = None
        self._hits = 0
        self._misses = 0
        self._stores = 0
        self._invalidations = 0

    def _global_signature(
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

    @staticmethod
    def _local_signature(
        image: np.ndarray,
        detection: SlingshotDetection,
    ) -> np.ndarray:
        x, y, width, height = detection.bbox
        frame_height, frame_width = image.shape[:2]

        if not (
            width > 0
            and height > 0
            and 0 <= x < x + width <= frame_width
            and 0 <= y < y + height <= frame_height
        ):
            raise ValueError("Invalid slingshot cache region")

        region = image[y : y + height, x : x + width]

        return region.copy()

    def store(
        self,
        image: np.ndarray,
        detection: SlingshotDetection,
        *,
        context: str,
        timestamp: float,
    ) -> None:
        validate_frame(image)
        validate_timestamp(timestamp)

        if not isinstance(context, str):
            raise TypeError("Invalid cache context type")

        if not context:
            raise ValueError("Empty cache context")

        height, width = image.shape[:2]
        ax, ay = detection.anchor

        if not (0 <= ax < width and 0 <= ay < height):
            raise ValueError("Slingshot anchor outside frame")

        global_signature = self._global_signature(image)

        local_signature = self._local_signature(
            image,
            detection,
        )

        self._entry = CacheEntry(
            detection=detection,
            frame_shape=image.shape,
            context=context,
            timestamp=timestamp,
            global_signature=global_signature,
            local_signature=local_signature,
        )

        self._stores += 1

    def _miss(
        self,
        reason: CacheReason,
        global_difference: float | None = None,
        local_difference: float | None = None,
    ) -> CacheDecision:
        self._misses += 1

        self.invalidate()

        return CacheDecision(
            detection=None,
            reason=reason,
            global_difference=global_difference,
            local_difference=local_difference,
        )

    def lookup(
        self,
        image: np.ndarray,
        *,
        context: str,
        timestamp: float,
    ) -> CacheDecision:
        validate_frame(image)
        validate_timestamp(timestamp)

        if not isinstance(context, str):
            raise TypeError("Invalid cache context type")

        if not context:
            raise ValueError("Empty cache context")

        entry = self._entry

        if entry is None:
            return self._miss(CacheReason.EMPTY)

        if entry.context != context:
            return self._miss(CacheReason.CONTEXT_CHANGED)

        if entry.frame_shape != image.shape:
            return self._miss(CacheReason.FRAME_SIZE_CHANGED)

        if timestamp < entry.timestamp:
            return self._miss(CacheReason.TIME_REVERSED)

        if timestamp - entry.timestamp >= self.config.max_age:
            return self._miss(CacheReason.EXPIRED)

        if entry.reuses >= self.config.max_reuses:
            return self._miss(CacheReason.REUSE_LIMIT)

        current_global = self._global_signature(image)

        global_difference = normalized_mad(
            entry.global_signature,
            current_global,
        )

        if global_difference > self.config.global_threshold:
            return self._miss(
                CacheReason.GLOBAL_CHANGE,
                global_difference=global_difference,
            )

        current_local = self._local_signature(
            image,
            entry.detection,
        )

        local_difference = normalized_mad(
            entry.local_signature,
            current_local,
        )

        if local_difference > self.config.local_threshold:
            return self._miss(
                CacheReason.LOCAL_CHANGE,
                global_difference=global_difference,
                local_difference=local_difference,
            )

        entry.reuses += 1
        self._hits += 1

        return CacheDecision(
            detection=entry.detection,
            reason=CacheReason.HIT,
            global_difference=global_difference,
            local_difference=local_difference,
        )
