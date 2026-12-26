from collections.abc import Callable
from math import isfinite
from time import monotonic, sleep

from yeet.control.camera import CameraController
from yeet.control.game import GameController
from yeet.vision.stability import SceneStabilizer, StabilityResult
from yeet.vision.state import GameState, StateDetection


class GameSession:
    def __init__(
        self,
        game: GameController,
        camera: CameraController,
        stabilizer: SceneStabilizer,
    ) -> None:
        self.game = game
        self.camera = camera
        self.stabilizer = stabilizer

    def wait_for_outcome(
        self,
        timeout: float = 20.0,
        poll_interval: float = 0.2,
        transition_seen: bool = False,
        observe: Callable[[], StateDetection] | None = None,
        *,
        require_terminal: bool = False,
    ) -> StateDetection:
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid outcome timeout")

        if not isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("Invalid polling interval")

        deadline = monotonic() + timeout

        while monotonic() < deadline:
            detection = observe() if observe is not None else self.game.detect_state()
            state = detection.state

            if state.terminal:
                return detection

            if state is GameState.TRANSITION:
                transition_seen = True

            if require_terminal and state is GameState.PAUSED:
                self.game.ensure_playing(
                    timeout=max(poll_interval, deadline - monotonic()),
                )

            if (
                not require_terminal
                and not transition_seen
                and state
                in (
                    GameState.PLAYING,
                    GameState.PAUSED,
                )
            ):
                return detection

            remaining = deadline - monotonic()

            if remaining > 0:
                sleep(min(poll_interval, remaining))

        raise TimeoutError("Game outcome did not resolve")

    def prepare_scene(
        self,
        timeout: float = 10.0,
        *,
        zoom_out: bool = True,
    ) -> StabilityResult:
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid preparation timeout")

        deadline = monotonic() + timeout

        detection = self.wait_for_outcome(
            timeout=timeout,
        )

        if detection.state.terminal:
            raise RuntimeError(f"Cannot prepare {detection.state.value} screen")

        remaining = deadline - monotonic()

        if remaining <= 0:
            raise TimeoutError("Scene preparation timed out")

        self.game.ensure_playing(timeout=remaining)

        if zoom_out:
            self.camera.zoom_out(settle=0)

        remaining = deadline - monotonic()

        if remaining <= 0:
            raise TimeoutError("Scene preparation timed out")

        result = self.stabilizer.wait(
            self.game.capture,
            timeout=remaining,
        )

        detection = self.game.detector.detect(result.frame)

        if detection.state is not GameState.PLAYING:
            raise RuntimeError(
                f"Unexpected state after preparation: {detection.state.value}"
            )

        return result
