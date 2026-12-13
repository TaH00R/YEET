from dataclasses import dataclass
from math import hypot, isfinite, sqrt

from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class TrajectorySample:
    time: float
    position: Point
    velocity: Point

    @property
    def speed(self) -> float:
        return hypot(self.velocity.x, self.velocity.y)


@dataclass(frozen=True, slots=True)
class Trajectory:
    projectile: Projectile

    def apex_time(self) -> float:
        return max(
            0.0,
            self.projectile.velocity.y / self.projectile.gravity,
        )

    def apex(self) -> Point:
        return self.projectile.position_at(self.apex_time())

    def maximum_height(self) -> float:
        return self.apex().y

    def landing_time(
        self,
        ground_y: float = 0.0,
    ) -> float | None:
        if not isfinite(ground_y):
            raise ValueError("Ground height must be finite")

        projectile = self.projectile
        vy = projectile.velocity.y
        gravity = projectile.gravity
        height = projectile.origin.y - ground_y

        discriminant = vy**2 + 2 * gravity * height

        if discriminant < 0:
            return None

        root = sqrt(discriminant)

        if vy < 0:
            time = 2 * height / (root - vy)
        else:
            time = (vy + root) / gravity

        return time if time >= 0 else None

    def landing_position(
        self,
        ground_y: float = 0.0,
    ) -> Point | None:
        time = self.landing_time(ground_y)

        if time is None:
            return None

        position = self.projectile.position_at(time)

        return Point(position.x, ground_y)

    def horizontal_range(
        self,
        ground_y: float = 0.0,
    ) -> float | None:
        time = self.landing_time(ground_y)

        if time is None:
            return None

        return self.projectile.velocity.x * time

    def sample_at(self, time: float) -> TrajectorySample:
        return TrajectorySample(
            time=time,
            position=self.projectile.position_at(time),
            velocity=self.projectile.velocity_at(time),
        )

    def sample(
        self,
        duration: float,
        count: int,
    ) -> tuple[TrajectorySample, ...]:
        if not isfinite(duration) or duration < 0:
            raise ValueError("Duration must be finite and nonnegative")

        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError("Sample count must be an integer")

        if count < 2:
            raise ValueError("At least two samples are required")

        return tuple(self.sample_at(duration * (i / (count - 1))) for i in range(count))

    def sample_until_landing(
        self,
        count: int,
        ground_y: float = 0.0,
    ) -> tuple[TrajectorySample, ...]:
        time = self.landing_time(ground_y)

        if time is None:
            raise ValueError("Projectile cannot reach the specified height")

        return self.sample(time, count)
