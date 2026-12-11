import subprocess

import cv2
import numpy as np

from yeet.capture.window import GameWindow, is_game_focused


def capture_frame(window: GameWindow) -> np.ndarray:
    if not is_game_focused(window):
        raise RuntimeError("Angry Birds window is not focused")

    result = subprocess.run(
        ["grim", "-t", "ppm", "-g", window.geometry, "-"],
        capture_output=True,
        check=True,
        timeout=5,
    )

    if not result.stdout:
        raise RuntimeError("Screen capture returned no data")

    buffer = np.frombuffer(result.stdout, dtype=np.uint8)

    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if frame is None:
        raise RuntimeError("Failed to decode captured frame")

    return frame
