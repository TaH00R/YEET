import json
import subprocess
from time import perf_counter_ns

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


def validate_flight_window(window: GameWindow) -> None:
    active_result = subprocess.run(
        ["hyprctl", "activewindow", "-j"],
        capture_output=True,
        text=True,
        check=True,
        timeout=2,
    )

    active = json.loads(active_result.stdout)

    if active.get("address") != window.address:
        raise RuntimeError("Game window lost focus")

    if tuple(active.get("at", ())) != (window.x, window.y):
        raise RuntimeError("Game window position changed")

    if tuple(active.get("size", ())) != (window.width, window.height):
        raise RuntimeError("Game window dimensions changed")


def capture_flight_frame(
    window: GameWindow,
) -> tuple[np.ndarray, int]:
    started = perf_counter_ns()

    result = subprocess.run(
        ["grim", "-t", "ppm", "-g", window.geometry, "-"],
        capture_output=True,
        check=True,
        timeout=2,
    )

    completed = perf_counter_ns()

    validate_flight_window(window)

    if not result.stdout:
        raise RuntimeError("Empty flight capture")

    frame = cv2.imdecode(
        np.frombuffer(result.stdout, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if frame is None:
        raise RuntimeError("Invalid flight capture")

    return frame, (started + completed) // 2
