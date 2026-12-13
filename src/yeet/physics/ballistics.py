from dataclasses import dataclass
from math import atan2, degrees, hypot, isfinite, sqrt

from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class BallisticSolution:
    projectile: Projectile
    target: Point
    flight_time: float

    @property
    def angle(self) -> float:
        velocity = self.projectile.velocity
        return degrees(atan2(velocity.y, velocity.x))

    @property
    def speed(self) -> float:
        velocity = self.projectile.velocity
        return hypot(velocity.x, velocity.y)

    @property
    def impact_velocity(self) -> Point:
        return self.projectile.velocity_at(self.flight_time)

    @property
    def impact_speed(self) -> float:
        velocity = self.impact_velocity
        return hypot(velocity.x, velocity.y)

    @property
    def miss_distance(self) -> float:
        position = self.projectile.position_at(self.flight_time)

        return hypot(
            position.x - self.target.x,
            position.y - self.target.y,
        )


def _validate_gravity(gravity: float) -> None:
    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Gravity must be finite and positive")


def solve_for_time(
    origin: Point,
    target: Point,
    flight_time: float,
    gravity: float,
) -> BallisticSolution:
    _validate_gravity(gravity)

    if not isfinite(flight_time) or flight_time <= 0:
        raise ValueError("Flight time must be finite and positive")

    dx = target.x - origin.x
    dy = target.y - origin.y

    velocity = Point(
        dx / flight_time,
        dy / flight_time + 0.5 * gravity * flight_time,
    )

    return BallisticSolution(
        projectile=Projectile(
            origin,
            velocity,
            gravity,
        ),
        target=target,
        flight_time=flight_time,
    )


def minimum_launch_speed(
    origin: Point,
    target: Point,
    gravity: float,
) -> float:
    _validate_gravity(gravity)

    dx = target.x - origin.x
    dy = target.y - origin.y

    distance = hypot(dx, dy)

    if dy < 0:
        height = dx * (dx / (distance - dy))
    else:
        height = distance + dy

    return sqrt(gravity * height)


def solve_ballistic(
    origin: Point,
    target: Point,
    speed: float,
    gravity: float,
) -> tuple[BallisticSolution, ...]:
    _validate_gravity(gravity)

    if not isfinite(speed) or speed < 0:
        raise ValueError("Speed must be finite and nonnegative")

    dx = target.x - origin.x
    dy = target.y - origin.y

    distance = hypot(dx, dy)

    if distance == 0:
        if speed == 0:
            return ()

        return (
            solve_for_time(
                origin,
                target,
                2 * speed / gravity,
                gravity,
            ),
        )

    speed_squared = speed * speed

    b = speed_squared - gravity * dy
    c = distance * distance

    discriminant = b * b - gravity * gravity * c

    tolerance = 1e-12 * max(
        b * b,
        gravity * gravity * c,
    )

    if discriminant < -tolerance or b <= 0:
        return ()

    if abs(discriminant) <= tolerance:
        squared_times = (2 * b / gravity**2,)
    else:
        root = sqrt(discriminant)

        high = 2 * (b + root) / gravity**2
        low = 2 * c / (b + root)

        squared_times = (low, high)

    return tuple(
        solve_for_time(
            origin,
            target,
            sqrt(squared_time),
            gravity,
        )
        for squared_time in squared_times
    )
