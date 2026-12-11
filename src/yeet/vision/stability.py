import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from yeet.vision.motion import MotionStats, analyze_motion, is_stable
from yeet.vision.preprocessing import grayscale


@dataclass(frozen=True, slots=True)
class StabilityResult:
    frame: NDArray[np.uint8]
    elapsed_seconds: float
    comparisons: int
    consecutive_stable: int
    last_motion: MotionStats


class SceneStabilizer:
    def __init__(
        self,
        required_frames: int = 5,
        pixel_threshold: int = 15,
        max_mean_difference: float = 0.5,
        max_changed_ratio: float = 0.005,
        sample_interval: float = 0.1,
    ) -> None:
        if type(required_frames) is not int or required_frames <= 0:
            raise ValueError("Required frames must be a positive integer")

        if type(pixel_threshold) is not int:
            raise TypeError("Pixel threshold must be an integer")

        if not 0 <= pixel_threshold <= 255:
            raise ValueError("Invalid pixel threshold")

        if (
            not math.isfinite(max_mean_difference)
            or not 0 <= max_mean_difference <= 255
        ):
            raise ValueError("Invalid mean difference threshold")

        if not math.isfinite(max_changed_ratio) or not 0 <= max_changed_ratio <= 1:
            raise ValueError("Invalid changed ratio threshold")

        if not math.isfinite(sample_interval) or sample_interval <= 0:
            raise ValueError("Invalid sample interval")

        self.required_frames = required_frames
        self.pixel_threshold = pixel_threshold
        self.max_mean_difference = max_mean_difference
        self.max_changed_ratio = max_changed_ratio
        self.sample_interval = sample_interval

    def wait(
        self,
        capture: Callable[[], NDArray[np.uint8]],
        timeout: float = 10.0,
    ) -> StabilityResult:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be finite and positive")

        start = time.monotonic()
        deadline = start + timeout

        previous = grayscale(capture())

        consecutive = 0
        comparisons = 0

        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()

            if remaining < self.sample_interval:
                break

            time.sleep(self.sample_interval)

            frame = capture()
            current = grayscale(frame)

            motion = analyze_motion(
                previous,
                current,
                pixel_threshold=self.pixel_threshold,
            )

            comparisons += 1

            stable = is_stable(
                motion,
                max_mean_difference=self.max_mean_difference,
                max_changed_ratio=self.max_changed_ratio,
            )

            if stable:
                consecutive += 1
            else:
                consecutive = 0

            now = time.monotonic()

            if now >= deadline:
                break

            if consecutive >= self.required_frames:
                return StabilityResult(
                    frame=frame,
                    elapsed_seconds=now - start,
                    comparisons=comparisons,
                    consecutive_stable=consecutive,
                    last_motion=motion,
                )

            previous = current

        raise TimeoutError(f"Scene did not stabilize after {comparisons} comparisons")
