from dataclasses import dataclass
from math import hypot, isfinite


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float

    def __post_init__(self) -> None:
        if not isfinite(self.x) or not isfinite(self.y):
            raise ValueError("Point coordinates must be finite")

    def distance_to(self, other: "Point") -> float:
        return hypot(
            self.x - other.x,
            self.y - other.y,
        )

    def as_tuple(self) -> tuple[float, float]:
        return self.x, self.y


@dataclass(frozen=True, slots=True)
class FrameSize:
    width: int
    height: int

    def __post_init__(self) -> None:
        if (
            type(self.width) is not int
            or type(self.height) is not int
            or self.width <= 0
            or self.height <= 0
        ):
            raise ValueError("Invalid frame dimensions")

    @property
    def area(self) -> int:
        return self.width * self.height

    def contains(self, point: Point) -> bool:
        return 0 <= point.x < self.width and 0 <= point.y < self.height


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        values = (
            self.x,
            self.y,
            self.width,
            self.height,
        )

        if any(type(value) is not int for value in values):
            raise ValueError("Bounding box values must be integers")

        if self.width <= 0 or self.height <= 0:
            raise ValueError("Invalid bounding box dimensions")

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Point:
        return Point(
            self.x + self.width / 2,
            self.y + self.height / 2,
        )

    def contains(self, point: Point) -> bool:
        return self.x <= point.x < self.right and self.y <= point.y < self.bottom

    def intersection_area(self, other: "BoundingBox") -> int:
        width = max(
            0,
            min(self.right, other.right) - max(self.x, other.x),
        )

        height = max(
            0,
            min(self.bottom, other.bottom) - max(self.y, other.y),
        )

        return width * height

    def iou(self, other: "BoundingBox") -> float:
        intersection = self.intersection_area(other)

        union = self.area + other.area - intersection

        return intersection / union

    def clip(self, frame: FrameSize) -> "BoundingBox | None":
        x0 = max(0, self.x)
        y0 = max(0, self.y)

        x1 = min(frame.width, self.right)
        y1 = min(frame.height, self.bottom)

        if x1 <= x0 or y1 <= y0:
            return None

        return BoundingBox(
            x0,
            y0,
            x1 - x0,
            y1 - y0,
        )

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height


def normalize_point(
    point: Point,
    frame: FrameSize,
) -> Point:
    return Point(
        point.x / frame.width,
        point.y / frame.height,
    )


def denormalize_point(
    point: Point,
    frame: FrameSize,
) -> Point:
    return Point(
        point.x * frame.width,
        point.y * frame.height,
    )


@dataclass(frozen=True, slots=True)
class SlingshotCoordinates:
    origin: Point
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid coordinate scale")

    def to_relative(self, point: Point) -> Point:
        return Point(
            (point.x - self.origin.x) / self.scale,
            (self.origin.y - point.y) / self.scale,
        )

    def to_screen(self, point: Point) -> Point:
        return Point(
            self.origin.x + point.x * self.scale,
            self.origin.y - point.y * self.scale,
        )
