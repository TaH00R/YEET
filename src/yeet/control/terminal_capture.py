import numpy as np

from yeet.capture.window import (
    find_game_window,
    focus_game_window,
)
from yeet.control.game import GameController
from yeet.vision.state import StateDetection


class TerminalCapture:
    def __init__(self, game: GameController):
        self.game = game
        self.window = game.mouse.mapper.window
        self.refocused = False

    def validate_window(self, current):
        if (
            current.address != self.window.address
            or current.geometry != self.window.geometry
            or current.monitor != self.window.monitor
        ):
            raise RuntimeError("Terminal window geometry changed")

    def capture(self) -> np.ndarray:
        try:
            return self.game.capture()

        except RuntimeError as error:
            if str(error) != "Angry Birds window is not focused" or self.refocused:
                raise

            self.refocused = True

            self.validate_window(find_game_window())

            current = focus_game_window()

            self.validate_window(current)

            return self.game.capture()

    def detect_state(self) -> StateDetection:
        return self.game.detector.detect(self.capture())
