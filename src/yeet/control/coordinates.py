import math
from dataclasses import dataclass

from yeet.capture.window import GameWindow


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class InputCalibration:
    scale_x: float
    scale_y: float
    offset_x: float = 0.0
    offset_y: float = 0.0

    def __post_init__(self) -> None:
        values = (
            self.scale_x,
            self.scale_y,
            self.offset_x,
            self.offset_y,
        )

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Calibration values must be finite")

        if self.scale_x <= 0 or self.scale_y <= 0:
            raise ValueError("Calibration scales must be positive")

    def desktop_to_device(self, point: Point) -> Point:
        return Point(
            (point.x - self.offset_x) / self.scale_x,
            (point.y - self.offset_y) / self.scale_y,
        )

    def device_to_desktop(self, point: Point) -> Point:
        return Point(
            point.x * self.scale_x + self.offset_x,
            point.y * self.scale_y + self.offset_y,
        )


@dataclass(frozen=True, slots=True)
class CoordinateMapper:
    window: GameWindow
    frame_width: int
    frame_height: int
    calibration: InputCalibration

    def __post_init__(self) -> None:
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError("Frame dimensions must be positive")

        if self.window.width <= 0 or self.window.height <= 0:
            raise ValueError("Window dimensions must be positive")

    @property
    def scale_x(self) -> float:
        return self.frame_width / self.window.width

    @property
    def scale_y(self) -> float:
        return self.frame_height / self.window.height

    def image_to_desktop(self, point: Point) -> Point:
        return Point(
            self.window.x + point.x / self.scale_x,
            self.window.y + point.y / self.scale_y,
        )

    def desktop_to_image(self, point: Point) -> Point:
        return Point(
            (point.x - self.window.x) * self.scale_x,
            (point.y - self.window.y) * self.scale_y,
        )

    def image_to_device(self, point: Point) -> Point:
        desktop = self.image_to_desktop(point)
        return self.calibration.desktop_to_device(desktop)

    def device_to_image(self, point: Point) -> Point:
        desktop = self.calibration.device_to_desktop(point)
        return self.desktop_to_image(desktop)

    def contains_image_point(self, point: Point) -> bool:
        return 0 <= point.x < self.frame_width and 0 <= point.y < self.frame_height

    def device_position(self, point: Point) -> tuple[int, int]:
        if not self.contains_image_point(point):
            raise ValueError("Point lies outside the captured image")

        device = self.image_to_device(point)

        return round(device.x), round(device.y)


@dataclass(frozen=True, slots=True)
class PullbackDelivery:
    mapper: CoordinateMapper
    anchor: Point
    scale: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid pullback scale")

    def __call__(self, pullback):
        device = self.mapper.image_to_device(
            Point(
                self.anchor.x - pullback.x * self.scale,
                self.anchor.y + pullback.y * self.scale,
            )
        )

        reached = self.mapper.device_to_image(Point(round(device.x), round(device.y)))

        return type(pullback)(
            (self.anchor.x - reached.x) / self.scale,
            (reached.y - self.anchor.y) / self.scale,
        )
