import time
from pathlib import Path

import cv2

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
    Point,
)
from yeet.control.mouse import MouseController
from yeet.vision.state import GameState, GameStateDetector


def main() -> None:
    detector = GameStateDetector()

    window = focus_game_window()
    time.sleep(1)

    frame = capture_frame(window)

    mapper = CoordinateMapper(
        window=window,
        frame_width=frame.shape[1],
        frame_height=frame.shape[0],
        calibration=InputCalibration(2.0, 2.0),
    )

    mouse = MouseController(mapper)
    detection = detector.detect(frame)

    print("========== RESUME DEBUG ==========", flush=True)
    print(f"Initial state: {detection.state.value}", flush=True)

    if detection.state is not GameState.PAUSED:
        print("Game is not paused. Aborting.", flush=True)
        return

    target = detection.resume.center
    expected = mapper.image_to_desktop(target)

    print(f"Image target: {target}", flush=True)
    print(f"Expected desktop: {expected}", flush=True)

    mouse.move(target)
    time.sleep(0.5)

    print(f"Actual desktop: {mouse.cursor_position()}", flush=True)

    directory = Path("data/debug")
    directory.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(directory / "before_resume.png"),
        capture_frame(window),
    )

    print("Clicking in 3 seconds...", flush=True)
    time.sleep(3)

    mouse.click(target)

    time.sleep(0.2)

    mouse.move(
        Point(
            mapper.frame_width / 2,
            mapper.frame_height / 2,
        )
    )

    time.sleep(0.3)

    for index in range(15):
        frame = capture_frame(window)
        result = detector.detect(frame)

        print(
            f"Frame {index + 1:02d} | "
            f"State: {result.state.value:7s} | "
            f"Resume: {result.resume.confidence:.6f} | "
            f"Pause: {result.pause.confidence:.6f}",
            flush=True,
        )

        if index in (0, 4, 14):
            cv2.imwrite(
                str(directory / f"after_resume_{index + 1}.png"),
                frame,
            )

        time.sleep(0.2)

    print("========== DEBUG COMPLETE ==========", flush=True)


if __name__ == "__main__":
    main()
