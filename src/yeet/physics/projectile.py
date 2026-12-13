from dataclasses import dataclass
from math import cos, isfinite, radians, sin

from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class Projectile:
    origin: Point
    velocity: Point
    gravity: float

    def __post_init__(self) -> None:
        if not isfinite(self.gravity) or self.gravity <= 0:
            raise ValueError("Gravity must be finite and positive")

    @classmethod
    def from_angle(
        cls,
        origin: Point,
        speed: float,
        angle: float,
        gravity: float,
    ) -> "Projectile":
        if not isfinite(speed) or speed < 0:
            raise ValueError("Speed must be finite and nonnegative")

        if not isfinite(angle):
            raise ValueError("Angle must be finite")

        theta = radians(angle)

        return cls(
            origin,
            Point(
                speed * cos(theta),
                speed * sin(theta),
            ),
            gravity,
        )

    def position_at(self, time: float) -> Point:
        self._validate_time(time)

        return Point(
            self.origin.x + self.velocity.x * time,
            self.origin.y + self.velocity.y * time - 0.5 * self.gravity * time**2,
        )

    def velocity_at(self, time: float) -> Point:
        self._validate_time(time)

        return Point(
            self.velocity.x,
            self.velocity.y - self.gravity * time,
        )

    @staticmethod
    def _validate_time(time: float) -> None:
        if not isfinite(time) or time < 0:
            raise ValueError("Time must be finite and nonnegative")
