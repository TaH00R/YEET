import math
import subprocess
import time

from yeet.capture.window import (
    find_game_window,
    is_game_focused,
)
from yeet.control.coordinates import (
    CoordinateMapper,
    Point,
)


class MouseController:
    def __init__(self, mapper: CoordinateMapper) -> None:
        self.mapper = mapper

    def _run(self, *args: str) -> None:
        subprocess.run(
            ["ydotool", *args],
            capture_output=True,
            check=True,
            timeout=5,
        )

    def _ensure_focused(self) -> None:
        window = self.mapper.window

        if not is_game_focused(window):
            raise RuntimeError("Angry Birds window is not focused")

        current = find_game_window()

        if current.address != window.address or current.geometry != window.geometry:
            raise RuntimeError("Game window geometry has changed")

    def move(self, point: Point) -> None:
        x, y = self.mapper.device_position(point)

        self._ensure_focused()

        self._run(
            "mousemove",
            "--absolute",
            "-x",
            str(x),
            "-y",
            str(y),
        )

    def cursor_position(self) -> Point:
        result = subprocess.run(
            ["hyprctl", "cursorpos"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )

        x, y = result.stdout.strip().split(",")

        return Point(float(x), float(y))

    def press(self) -> None:
        self._ensure_focused()
        self._run("click", "0x40")

    def release(self) -> None:
        self._run("click", "0x80")

    def click(
        self,
        point: Point,
        hold: float = 0.3,
    ) -> None:
        if not math.isfinite(hold) or hold < 0:
            raise ValueError("Hold duration must be finite and non-negative")

        self.move(point)
        time.sleep(0.1)

        try:
            self.press()
            time.sleep(hold)
        finally:
            self.release()

    def drag(
        self,
        start: Point,
        end: Point,
        duration: float = 0.5,
        steps: int = 10,
        hold: float = 0.3,
    ) -> None:
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Duration must be finite and positive")

        if steps <= 0:
            raise ValueError("Steps must be positive")

        if not math.isfinite(hold) or hold < 0:
            raise ValueError("Hold duration must be finite and non-negative")

        self.mapper.device_position(start)
        self.mapper.device_position(end)

        self.move(start)
        time.sleep(0.1)

        interval = duration / steps

        try:
            self.press()
            time.sleep(hold)

            for step in range(1, steps + 1):
                t = step / steps

                point = Point(
                    start.x + t * (end.x - start.x),
                    start.y + t * (end.y - start.y),
                )

                self.move(point)
                time.sleep(interval)

            time.sleep(hold)

        finally:
            self.release()

    def scroll(self, vertical: int = 0, horizontal: int = 0) -> None:
        if type(vertical) is not int or type(horizontal) is not int:
            raise TypeError("Scroll amounts must be integers")

        if vertical == 0 and horizontal == 0:
            return

        self._ensure_focused()

        self._run(
            "mousemove",
            "--wheel",
            "-x",
            str(horizontal),
            "-y",
            str(vertical),
        )
