from math import isfinite
from pathlib import Path
from time import monotonic, sleep

import cv2

from yeet.control.coordinates import Point
from yeet.control.game import GameController
from yeet.vision.outcome import OutcomeAction
from yeet.vision.result_completion import ResultCompletionDetector
from yeet.vision.state import GameState
from yeet.vision.ui_matching import (
    match_ui_template,
    reference_size,
)


class LevelNavigator:
    def __init__(
        self,
        game: GameController,
        directory: Path = Path("data/templates"),
        threshold: float = 0.85,
    ):
        if not isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Invalid navigation threshold")

        self.game = game
        self.threshold = threshold
        self.reference_size = reference_size(directory)

        self.completion = ResultCompletionDetector(directory / "result_best.png")

        self.templates = {}

        for name in ("restart", "next_level"):
            template = cv2.imread(
                str(directory / f"{name}.png"),
                cv2.IMREAD_GRAYSCALE,
            )

            if template is None or template.std() < 1:
                raise RuntimeError(f"Invalid navigation template: {name}")

            self.templates[name] = template

    def locate(self, frame, name):
        template = self.templates[name]

        height, width = frame.shape[:2]

        left = round(width * 0.25)
        top = round(height * 0.60)
        right = round(width * 0.75)
        bottom = round(height * 0.95)

        region = frame[top:bottom, left:right]

        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

        match = match_ui_template(
            gray,
            template,
            frame.shape,
            self.reference_size,
        )

        if match is None:
            raise RuntimeError("Navigation template exceeds search region")

        confidence, location, (tw, th) = match

        if confidence < self.threshold:
            raise RuntimeError(f"{name} button not recognized: {confidence:.4f}")

        point = Point(
            left + location[0] + tw / 2,
            top + location[1] + th / 2,
        )

        return point, float(confidence)

    def navigate(
        self,
        action: OutcomeAction,
        *,
        expected_state: GameState,
        mastered: bool = False,
        timeout: float = 15.0,
    ):
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid navigation timeout")

        if action not in (
            OutcomeAction.RETRY,
            OutcomeAction.ADVANCE,
        ):
            raise ValueError("Invalid navigation action")

        if not expected_state.terminal:
            raise ValueError("Navigation requires a terminal state")

        if action is OutcomeAction.ADVANCE and (
            not mastered or expected_state is not GameState.VICTORY
        ):
            raise RuntimeError("Cannot advance an unmastered level")

        frame = self.game.capture()
        state = self.game.detector.detect(frame).state

        if state is not expected_state:
            raise RuntimeError("Game state changed before navigation")

        if state is GameState.VICTORY and not self.completion.detected(frame):
            raise RuntimeError("Victory results are not complete")

        name = "next_level" if action is OutcomeAction.ADVANCE else "restart"

        point, confidence = self.locate(frame, name)

        print(f"Navigation: {name} | Confidence: {confidence:.4f} | Position: {point}")

        self.game.mouse.click(point)

        sleep(0.5)
        self.game.park_cursor()

        deadline = monotonic() + timeout
        consecutive = 0

        while monotonic() < deadline:
            state = self.game.detect_state().state

            if state is GameState.PLAYING:
                consecutive += 1

                if consecutive >= 2:
                    return state

            elif state is GameState.PAUSED:
                self.game.ensure_playing()
                consecutive = 0

            else:
                consecutive = 0

            sleep(0.2)

        raise TimeoutError("Level navigation did not reach playing state")
