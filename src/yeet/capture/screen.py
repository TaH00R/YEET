import subprocess

import cv2
import numpy as np

from yeet.capture.window import (
    GameWindow,
    find_game_window,
    is_game_focused,
)


def validate_capture_window(window: GameWindow) -> None:
    if not is_game_focused(window):
        raise RuntimeError("Angry Birds window is not focused")

    current = find_game_window()

    if current.address != window.address:
        raise RuntimeError("Game window identity changed")

    if current.geometry != window.geometry:
        raise RuntimeError("Game window geometry changed")


def capture_frame(window: GameWindow) -> np.ndarray:
    validate_capture_window(window)

    result = subprocess.run(
        ["grim", "-t", "ppm", "-g", window.geometry, "-"],
        capture_output=True,
        check=True,
        timeout=5,
    )

    validate_capture_window(window)

    if not result.stdout:
        raise RuntimeError("Screen capture returned no data")

    buffer = np.frombuffer(
        result.stdout,
        dtype=np.uint8,
    )

    frame = cv2.imdecode(
        buffer,
        cv2.IMREAD_COLOR,
    )

    if frame is None:
        raise RuntimeError("Failed to decode captured frame")

    if not is_game_focused(window):
        raise RuntimeError("Angry Birds window is not focused")

    return frame
