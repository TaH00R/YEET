from dataclasses import dataclass
from math import ceil
from time import monotonic, sleep

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class LaunchVerificationConfig:
    timeout: float = 1.2
    interval: float = 0.04
    pixel_threshold: int = 25
    min_changed_fraction: float = 0.18
    min_consecutive: int = 2
    padding_ratio: float = 0.15

    def __post_init__(self):
        if self.timeout <= 0 or self.interval <= 0:
            raise ValueError("Invalid observation interval")

        if not 0 < self.pixel_threshold <= 255:
            raise ValueError("Invalid pixel threshold")

        if not 0 < self.min_changed_fraction <= 1:
            raise ValueError("Invalid changed fraction")

        if self.min_consecutive <= 0:
            raise ValueError("Invalid consecutive threshold")

        if self.padding_ratio < 0:
            raise ValueError("Invalid padding")


@dataclass(frozen=True, slots=True)
class LaunchVerificationResult:
    changed: bool
    observations: int
    consecutive: int
    maximum_changed_fraction: float
    elapsed_seconds: float


class LaunchVerifier:
    def __init__(
        self,
        config: LaunchVerificationConfig | None = None,
    ):
        self.config = config or LaunchVerificationConfig()

    def _crop(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> np.ndarray:
        height, width = image.shape[:2]

        x, y, w, h = bbox

        if w <= 0 or h <= 0:
            raise ValueError("Invalid bird bounding box")

        padding = ceil(max(w, h) * self.config.padding_ratio)

        x0 = max(0, x - padding)
        y0 = max(0, y - padding)
        x1 = min(width, x + w + padding)
        y1 = min(height, y + h + padding)

        if x0 >= x1 or y0 >= y1:
            raise ValueError("Bird outside image")

        return image[y0:y1, x0:x1]

    def changed_fraction(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> float:
        if reference.shape != current.shape:
            raise ValueError("Frame dimensions changed")

        before = self._crop(
            reference,
            bbox,
        )

        after = self._crop(
            current,
            bbox,
        )

        difference = cv2.absdiff(
            before,
            after,
        )

        changed = difference.max(axis=2) >= self.config.pixel_threshold

        return float(changed.mean())

    def verify(
        self,
        reference: np.ndarray,
        capture,
        bbox: tuple[int, int, int, int],
    ) -> LaunchVerificationResult:
        start = monotonic()

        observations = 0
        consecutive = 0
        maximum = 0.0

        while monotonic() - start < self.config.timeout:
            current = capture()

            fraction = self.changed_fraction(
                reference,
                current,
                bbox,
            )

            observations += 1
            maximum = max(maximum, fraction)

            if fraction >= self.config.min_changed_fraction:
                consecutive += 1
            else:
                consecutive = 0

            if consecutive >= self.config.min_consecutive:
                return LaunchVerificationResult(
                    changed=True,
                    observations=observations,
                    consecutive=consecutive,
                    maximum_changed_fraction=maximum,
                    elapsed_seconds=monotonic() - start,
                )

            sleep(self.config.interval)

        return LaunchVerificationResult(
            changed=False,
            observations=observations,
            consecutive=consecutive,
            maximum_changed_fraction=maximum,
            elapsed_seconds=monotonic() - start,
        )
