import math
import time

from yeet.control.coordinates import Point
from yeet.control.mouse import MouseController


class CameraController:
    def __init__(self, mouse: MouseController) -> None:
        self.mouse = mouse

    def _validate_point(self, point: Point) -> None:
        mapper = self.mouse.mapper

        if not (
            math.isfinite(point.x)
            and math.isfinite(point.y)
            and 0 <= point.x < mapper.frame_width
            and 0 <= point.y < mapper.frame_height
        ):
            raise ValueError("Invalid camera point")

    @staticmethod
    def _validate_delay(value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("Delay must be finite and non-negative")

    def _zoom(
        self,
        direction: int,
        steps: int,
        interval: float,
        settle: float,
        focus: Point | None = None,
    ) -> None:
        if type(steps) is not int or steps <= 0:
            raise ValueError("Steps must be a positive integer")

        if direction not in (-1, 1):
            raise ValueError("Invalid zoom direction")

        self._validate_delay(interval)
        self._validate_delay(settle)

        mapper = self.mouse.mapper

        if focus is None:
            focus = Point(
                mapper.frame_width / 2,
                mapper.frame_height / 2,
            )

        self._validate_point(focus)

        self.mouse.move(focus)
        time.sleep(0.3)

        for step in range(steps):
            self.mouse.scroll(vertical=direction)

            if step < steps - 1:
                time.sleep(interval)

        time.sleep(settle)

    def zoom_out(
        self,
        steps: int = 5,
        interval: float = 0.2,
        settle: float = 0.5,
        focus: Point | None = None,
    ) -> None:
        self._zoom(
            -1,
            steps,
            interval,
            settle,
            focus,
        )

    def zoom_in(
        self,
        steps: int = 3,
        interval: float = 0.2,
        settle: float = 0.5,
        focus: Point | None = None,
    ) -> None:
        self._zoom(
            1,
            steps,
            interval,
            settle,
            focus,
        )

    def toggle_native_zoom(
        self,
        button: Point,
        settle: float = 0.7,
    ) -> None:
        self._validate_point(button)
        self._validate_delay(settle)

        self.mouse.click(
            button,
            hold=0.1,
        )

        time.sleep(settle)

    def pan(
        self,
        start: Point,
        end: Point,
        duration: float = 0.5,
        steps: int = 10,
        settle: float = 0.5,
    ) -> None:
        self._validate_point(start)
        self._validate_point(end)
        self._validate_delay(settle)

        if start == end:
            raise ValueError("Camera pan must have nonzero displacement")

        self.mouse.drag(
            start,
            end,
            duration=duration,
            steps=steps,
            hold=0.1,
        )

        time.sleep(settle)
