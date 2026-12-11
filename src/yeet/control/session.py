from yeet.control.camera import CameraController
from yeet.control.game import GameController
from yeet.vision.stability import SceneStabilizer, StabilityResult
from yeet.vision.state import GameState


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

    def prepare_scene(
        self,
        timeout: float = 10.0,
    ) -> StabilityResult:
        self.game.ensure_playing()

        self.camera.zoom_out(settle=0)

        result = self.stabilizer.wait(
            self.game.capture,
            timeout=timeout,
        )

        detection = self.game.detector.detect(result.frame)

        if detection.state is not GameState.PLAYING:
            raise RuntimeError("Game is not playing after scene preparation")

        return result
