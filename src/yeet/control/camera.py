import math
import time

from yeet.control.coordinates import Point
from yeet.control.mouse import MouseController


class CameraController:
    def __init__(self, mouse: MouseController) -> None:
        self.mouse = mouse

    def zoom_out(
        self,
        steps: int = 5,
        interval: float = 0.2,
        settle: float = 0.5,
    ) -> None:
        if type(steps) is not int or steps <= 0:
            raise ValueError("Steps must be a positive integer")

        if not math.isfinite(interval) or interval < 0:
            raise ValueError("Interval must be finite and non-negative")

        if not math.isfinite(settle) or settle < 0:
            raise ValueError("Settle must be finite and non-negative")

        mapper = self.mouse.mapper

        center = Point(
            mapper.frame_width / 2,
            mapper.frame_height / 2,
        )

        self.mouse.move(center)
        time.sleep(0.3)

        for step in range(steps):
            self.mouse.scroll(vertical=-1)

            if step < steps - 1:
                time.sleep(interval)

        time.sleep(settle)
