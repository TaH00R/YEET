from dataclasses import dataclass
from math import hypot, isfinite


@dataclass(frozen=True, slots=True)
class Vec2:
    x: float = 0.0
    y: float = 0.0

    def __post_init__(self):
        if not isfinite(self.x) or not isfinite(self.y):
            raise ValueError("Invalid vector")

    def __add__(self, other):
        return Vec2(
            self.x + other.x,
            self.y + other.y,
        )

    def __sub__(self, other):
        return Vec2(
            self.x - other.x,
            self.y - other.y,
        )

    def __mul__(self, scalar):
        return Vec2(
            self.x * scalar,
            self.y * scalar,
        )

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        if scalar == 0:
            raise ZeroDivisionError

        return Vec2(
            self.x / scalar,
            self.y / scalar,
        )

    def __neg__(self):
        return Vec2(-self.x, -self.y)

    def dot(self, other):
        return self.x * other.x + self.y * other.y

    def cross(self, other):
        return self.x * other.y - self.y * other.x

    @property
    def length(self):
        return hypot(self.x, self.y)

    @property
    def length_squared(self):
        return self.dot(self)

    def normalized(self):
        length = self.length

        if length == 0:
            raise ValueError("Cannot normalize zero vector")

        return self / length

    def perpendicular(self):
        return Vec2(-self.y, self.x)


def angular_cross(angular_velocity, vector):
    return Vec2(
        -angular_velocity * vector.y,
        angular_velocity * vector.x,
    )
