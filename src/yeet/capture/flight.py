from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import perf_counter_ns, sleep

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class FlightFrame:
    index: int
    timestamp_ns: int
    capture_duration_ns: int
    image: NDArray[np.uint8]

    @property
    def capture_duration_ms(self) -> float:
        return self.capture_duration_ns / 1e6


@dataclass(frozen=True, slots=True)
class FlightRecording:
    frames: tuple[FlightFrame, ...]

    @property
    def duration(self) -> float:
        if len(self.frames) < 2:
            return 0.0

        return (self.frames[-1].timestamp_ns - self.frames[0].timestamp_ns) / 1e9

    @property
    def fps(self) -> float:
        if self.duration <= 0:
            return 0.0

        return (len(self.frames) - 1) / self.duration

    @property
    def memory_bytes(self) -> int:
        return sum(frame.image.nbytes for frame in self.frames)

    def timestamps(self) -> tuple[float, ...]:
        if not self.frames:
            return ()

        origin = self.frames[0].timestamp_ns

        return tuple((frame.timestamp_ns - origin) / 1e9 for frame in self.frames)


def record_flight(
    capture: Callable[[], NDArray[np.uint8]],
    duration: float,
    max_fps: float = 60,
    clock: Callable[[], int] = perf_counter_ns,
    sleeper: Callable[[float], None] = sleep,
) -> FlightRecording:
    if not isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive")

    if not isfinite(max_fps) or max_fps <= 0:
        raise ValueError("FPS must be finite and positive")

    interval_ns = max(1, round(1e9 / max_fps))
    start = clock()
    deadline = start + round(duration * 1e9)

    frames = []
    expected_shape = None

    while clock() < deadline:
        capture_start = clock()
        image = capture()
        capture_end = clock()

        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or image.size == 0
        ):
            raise ValueError("Invalid captured image")

        if expected_shape is None:
            expected_shape = image.shape

        if image.shape != expected_shape:
            raise RuntimeError("Frame dimensions changed")

        image = image.copy()
        image.flags.writeable = False

        frames.append(
            FlightFrame(
                index=len(frames),
                timestamp_ns=(capture_start + capture_end) // 2,
                capture_duration_ns=capture_end - capture_start,
                image=image,
            )
        )

        next_capture = capture_start + interval_ns
        remaining = min(next_capture, deadline) - clock()

        if remaining > 0:
            sleeper(remaining / 1e9)

    return FlightRecording(tuple(frames))
