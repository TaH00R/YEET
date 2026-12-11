import time

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.control.coordinates import CoordinateMapper, InputCalibration
from yeet.control.game import GameController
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
    game = GameController(mouse, detector)

    print("========== PAUSE RECOVERY TEST ==========", flush=True)

    initial = game.ensure_playing()

    print(f"Initial state: {initial.state.value}", flush=True)

    for cycle in range(1, 6):
        print(f"\nCYCLE {cycle}/5", flush=True)

        playing = game.detect_state()

        if playing.state is not GameState.PLAYING:
            raise RuntimeError("Expected playing state")

        mouse.click(playing.pause.center)
        time.sleep(0.2)

        game.park_cursor()
        time.sleep(0.5)

        paused = game.detect_state()

        print(f"After pause: {paused.state.value}", flush=True)

        if paused.state is not GameState.PAUSED:
            raise RuntimeError("Failed to verify paused state")

        start = time.perf_counter()

        resumed = game.ensure_playing()

        elapsed = (time.perf_counter() - start) * 1000

        print(f"After resume: {resumed.state.value}", flush=True)
        print(f"Recovery latency: {elapsed:.3f} ms", flush=True)

        time.sleep(0.5)

    print("\nSuccessful recovery cycles: 5/5", flush=True)
    print("========== TEST COMPLETE ==========", flush=True)


if __name__ == "__main__":
    main()
