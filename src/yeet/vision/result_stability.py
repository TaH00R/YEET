from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import monotonic, sleep

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class ResultStabilityConfig:
    min_wait: float = 3.0
    timeout: float = 20.0
    poll_interval: float = 0.2
    stable_frames: int = 6
    pixel_threshold: int = 12
    max_changed_ratio: float = 0.002
    min_star_coverage: float = 0.10
    max_missing_frames: int = 4

    def __post_init__(self) -> None:
        values = (
            self.min_wait,
            self.timeout,
            self.poll_interval,
            self.max_changed_ratio,
            self.min_star_coverage,
        )

        if not all(isfinite(value) for value in values):
            raise ValueError("Non-finite stability configuration")

        if self.min_wait < 0:
            raise ValueError("Invalid minimum wait")

        if self.timeout <= self.min_wait:
            raise ValueError("Invalid timeout")

        if self.poll_interval <= 0:
            raise ValueError("Invalid polling interval")

        if type(self.max_missing_frames) is not int or self.max_missing_frames < 0:
            raise ValueError("Invalid missing frame budget")

        if self.stable_frames < 2:
            raise ValueError("Invalid stable frame count")

        if not 0 <= self.pixel_threshold <= 255:
            raise ValueError("Invalid pixel threshold")

        if not 0 <= self.max_changed_ratio <= 1:
            raise ValueError("Invalid changed ratio")

        if not 0 < self.min_star_coverage <= 1:
            raise ValueError("Invalid star coverage")


@dataclass(frozen=True, slots=True)
class ResultStability:
    frame: NDArray[np.uint8]
    elapsed_seconds: float
    samples: int
    consecutive_stable: int
    changed_ratio: float
    star_coverages: tuple[float, ...]


def crop_region(
    frame: NDArray[np.uint8],
    region: tuple[float, float, float, float],
) -> NDArray[np.uint8]:
    height, width = frame.shape[:2]

    x0, y0, x1, y1 = region

    return frame[
        round(y0 * height) : round(y1 * height),
        round(x0 * width) : round(x1 * width),
    ]


def extract_star_region(
    frame: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    return crop_region(
        frame,
        (0.30, 0.20, 0.70, 0.54),
    )


def extract_score_region(
    frame: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    return crop_region(
        frame,
        (0.38, 0.54, 0.62, 0.68),
    )


def star_coverages(
    frame: NDArray[np.uint8],
) -> tuple[float, ...]:
    region = extract_star_region(frame)

    hsv = cv2.cvtColor(
        region,
        cv2.COLOR_BGR2HSV,
    )

    mask = cv2.inRange(
        hsv,
        np.array([10, 65, 120], dtype=np.uint8),
        np.array([40, 255, 255], dtype=np.uint8),
    )

    return tuple(
        float(np.count_nonzero(section) / section.size)
        for section in np.array_split(mask, 3, axis=1)
    )


def changed_ratio(
    previous: NDArray[np.uint8],
    current: NDArray[np.uint8],
    threshold: int,
) -> float:
    if previous.shape != current.shape:
        raise ValueError("Frame dimensions changed")

    difference = cv2.absdiff(
        previous,
        current,
    )

    changed = np.max(difference, axis=2) > threshold

    return float(np.count_nonzero(changed) / changed.size)


def result_changed_ratio(
    previous: NDArray[np.uint8],
    current: NDArray[np.uint8],
    threshold: int,
) -> float:
    return max(
        changed_ratio(
            extract_star_region(previous),
            extract_star_region(current),
            threshold,
        ),
        changed_ratio(
            extract_score_region(previous),
            extract_score_region(current),
            threshold,
        ),
    )


class ResultStabilizer:
    def __init__(
        self,
        config: ResultStabilityConfig | None = None,
    ) -> None:
        self.config = config or ResultStabilityConfig()

    def wait(
        self,
        capture: Callable[[], NDArray[np.uint8]],
        *,
        is_victory: Callable[[NDArray[np.uint8]], bool],
        clock: Callable[[], float] = monotonic,
        sleeper: Callable[[float], None] = sleep,
        on_sample: Callable | None = None,
        is_complete: Callable[[NDArray[np.uint8]], bool] | None = None,
    ) -> ResultStability:
        config = self.config

        start = clock()
        deadline = start + config.timeout

        previous = None
        stable = 0
        samples = 0
        missing = 0

        while clock() < deadline:
            frame = capture()

            samples += 1

            if not is_victory(frame):
                missing += 1
                stable = 0
                previous = None

                if missing > config.max_missing_frames:
                    raise RuntimeError(
                        "Victory screen disappeared during stabilization"
                    )

                remaining = deadline - clock()

                if remaining > 0:
                    sleeper(min(config.poll_interval, remaining))

                continue

            missing = 0

            coverage = star_coverages(frame)

            has_star = coverage[0] >= config.min_star_coverage

            ratio = 1.0

            if previous is not None:
                ratio = result_changed_ratio(
                    previous,
                    frame,
                    config.pixel_threshold,
                )

            elapsed = clock() - start

            complete = is_complete is None or is_complete(frame)

            if ratio <= config.max_changed_ratio and has_star and complete:
                stable += 1
            else:
                stable = 0

            if on_sample is not None:
                on_sample(
                    frame,
                    elapsed,
                    coverage,
                    ratio,
                    stable,
                )

            if (
                elapsed >= config.min_wait
                and stable >= config.stable_frames
                and clock() <= deadline
            ):
                return ResultStability(
                    frame=frame.copy(),
                    elapsed_seconds=elapsed,
                    samples=samples,
                    consecutive_stable=stable,
                    changed_ratio=ratio,
                    star_coverages=coverage,
                )

            previous = frame.copy()

            remaining = deadline - clock()

            if remaining > 0:
                sleeper(min(config.poll_interval, remaining))

        raise TimeoutError("Victory results did not stabilize")
