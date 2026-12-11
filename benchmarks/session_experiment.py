import time
from pathlib import Path

import cv2

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.control.camera import CameraController
from yeet.control.coordinates import CoordinateMapper, InputCalibration
from yeet.control.game import GameController
from yeet.control.mouse import MouseController
from yeet.control.session import GameSession
from yeet.vision.stability import SceneStabilizer
from yeet.vision.state import GameStateDetector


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
    game = GameController(mouse, detector)
    camera = CameraController(mouse)
    stabilizer = SceneStabilizer()

    session = GameSession(
        game=game,
        camera=camera,
        stabilizer=stabilizer,
    )

    print("========== SESSION EXPERIMENT ==========", flush=True)
    print("Preparing gameplay scene...", flush=True)

    start = time.perf_counter()

    result = session.prepare_scene()

    elapsed = time.perf_counter() - start

    print(f"Preparation time: {elapsed * 1000:.3f} ms")
    print(f"Stabilization time: {result.elapsed_seconds * 1000:.3f} ms")
    print(f"Frame comparisons: {result.comparisons}")
    print(f"Consecutive stable: {result.consecutive_stable}")
    print(f"Mean difference: {result.last_motion.mean_difference:.6f}")
    print(f"Changed ratio: {result.last_motion.changed_ratio * 100:.6f}%")
    print(f"Frame shape: {result.frame.shape}")

    destination = Path("data/debug/prepared_scene.png")
    destination.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(destination), result.frame):
        raise RuntimeError("Failed to save prepared scene")

    print(f"Saved scene: {destination}")
    print("========== EXPERIMENT COMPLETE ==========", flush=True)


if __name__ == "__main__":
    main()
