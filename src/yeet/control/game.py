import math
import time

import numpy as np
from numpy.typing import NDArray

from yeet.capture.screen import capture_frame
from yeet.control.coordinates import Point
from yeet.control.mouse import MouseController
from yeet.vision.state import (
    GameState,
    GameStateDetector,
    StateDetection,
)


class GameController:
    def __init__(
        self,
        mouse: MouseController,
        detector: GameStateDetector,
    ) -> None:
        self.mouse = mouse
        self.detector = detector

    def capture(self) -> NDArray[np.uint8]:
        frame = capture_frame(self.mouse.mapper.window)

        expected = (
            self.mouse.mapper.frame_height,
            self.mouse.mapper.frame_width,
        )

        if frame.shape[:2] != expected:
            raise RuntimeError("Frame dimensions have changed")

        return frame

    def park_cursor(self) -> None:
        mapper = self.mouse.mapper

        self.mouse.move(
            Point(
                mapper.frame_width / 2,
                mapper.frame_height / 2,
            )
        )

    def detect_state(self) -> StateDetection:
        return self.detector.detect(self.capture())

    def ensure_playing(
        self,
        timeout: float = 3.0,
        poll_interval: float = 0.1,
    ) -> StateDetection:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be finite and positive")

        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("Poll interval must be finite and positive")

        self.park_cursor()
        time.sleep(0.3)

        detection = self.detect_state()

        if detection.state is GameState.PLAYING:
            return detection

        if detection.state is not GameState.PAUSED:
            raise RuntimeError("Cannot resume an unknown game state")

        self.mouse.click(detection.resume.center)

        time.sleep(0.2)

        self.park_cursor()
        time.sleep(0.3)

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            detection = self.detect_state()

            if detection.state is GameState.PLAYING:
                return detection

            remaining = deadline - time.monotonic()

            if remaining > 0:
                time.sleep(min(poll_interval, remaining))

        raise TimeoutError("Game did not enter playing state")
