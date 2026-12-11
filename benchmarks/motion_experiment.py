import time

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.control.camera import CameraController
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
)
from yeet.control.mouse import MouseController
from yeet.vision.motion import analyze_motion, is_stable


def main() -> None:
    window = focus_game_window()
    time.sleep(1)

    previous = capture_frame(window)

    mapper = CoordinateMapper(
        window=window,
        frame_width=previous.shape[1],
        frame_height=previous.shape[0],
        calibration=InputCalibration(2.0, 2.0),
    )

    camera = CameraController(MouseController(mapper))

    print("========== MOTION EXPERIMENT ==========", flush=True)

    def observe(label: str, samples: int) -> None:
        nonlocal previous

        print(f"\n{label}", flush=True)

        for index in range(samples):
            current = capture_frame(window)
            motion = analyze_motion(previous, current)

            print(
                f"Frame {index + 1:02d} | "
                f"Mean: {motion.mean_difference:7.3f} | "
                f"Changed: {motion.changed_ratio * 100:7.3f}% | "
                f"Max: {motion.maximum_difference:3d} | "
                f"Stable: {is_stable(motion)}",
                flush=True,
            )

            previous = current
            time.sleep(0.1)

    observe("INITIAL SCENE", 10)

    camera.zoom_out(settle=0)

    observe("AFTER ZOOM", 30)

    print("\n========== EXPERIMENT COMPLETE ==========", flush=True)


if __name__ == "__main__":
    main()
