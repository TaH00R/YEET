from collections.abc import Sequence
from dataclasses import dataclass
from math import copysign, hypot, isfinite, sqrt

from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class CollisionBox:
    identifier: str
    minimum: Point
    maximum: Point

    def __post_init__(self):
        if not all(
            isfinite(value)
            for value in (
                *self.minimum.as_tuple(),
                *self.maximum.as_tuple(),
            )
        ):
            raise ValueError("Bounds must be finite")

        if self.minimum.x > self.maximum.x or self.minimum.y > self.maximum.y:
            raise ValueError("Invalid bounding box")

    @property
    def width(self) -> float:
        return self.maximum.x - self.minimum.x

    @property
    def height(self) -> float:
        return self.maximum.y - self.minimum.y

    def contains(
        self,
        point: Point,
        tolerance: float = 1e-8,
    ) -> bool:
        return (
            self.minimum.x - tolerance <= point.x <= self.maximum.x + tolerance
            and self.minimum.y - tolerance <= point.y <= self.maximum.y + tolerance
        )

    def expanded(self, radius: float) -> "CollisionBox":
        if not isfinite(radius) or radius < 0:
            raise ValueError("Invalid expansion radius")

        return CollisionBox(
            self.identifier,
            Point(
                self.minimum.x - radius,
                self.minimum.y - radius,
            ),
            Point(
                self.maximum.x + radius,
                self.maximum.y + radius,
            ),
        )


@dataclass(frozen=True, slots=True)
class Collision:
    obstacle: CollisionBox
    time: float
    position: Point
    velocity: Point

    @property
    def speed(self) -> float:
        return hypot(*self.velocity.as_tuple())

    def kinetic_energy(self, mass: float) -> float:
        if not isfinite(mass) or mass <= 0:
            raise ValueError("Mass must be finite and positive")

        return 0.5 * mass * self.speed**2

    def momentum(self, mass: float) -> Point:
        if not isfinite(mass) or mass <= 0:
            raise ValueError("Mass must be finite and positive")

        return Point(
            mass * self.velocity.x,
            mass * self.velocity.y,
        )


def _quadratic_roots(
    a: float,
    b: float,
    c: float,
) -> tuple[float, ...]:
    if a == 0:
        if b == 0:
            return ()

        return (-c / b,)

    discriminant = b**2 - 4 * a * c

    tolerance = 1e-12 * max(
        1.0,
        b**2,
        abs(4 * a * c),
    )

    if discriminant < -tolerance:
        return ()

    if discriminant <= 0:
        return (-b / (2 * a),)

    root = sqrt(discriminant)

    q = -0.5 * (b + copysign(root, b))

    if q == 0:
        return (-b / (2 * a),)

    return tuple(sorted((q / a, c / q)))


def _validate_query(
    duration: float,
    radius: float,
):
    if not isfinite(duration) or duration < 0:
        raise ValueError("Invalid collision duration")

    if not isfinite(radius) or radius < 0:
        raise ValueError("Invalid bird radius")


def _collision_time(
    projectile: Projectile,
    box: CollisionBox,
    duration: float,
) -> float | None:
    ox = projectile.origin.x
    oy = projectile.origin.y
    vx = projectile.velocity.x
    vy = projectile.velocity.y
    gravity = projectile.gravity
    acceleration = -0.5 * gravity

    xmin = box.minimum.x
    xmax = box.maximum.x
    ymin = box.minimum.y
    ymax = box.maximum.y

    tolerance = 1e-8

    left = xmin - tolerance
    right = xmax + tolerance
    bottom = ymin - tolerance
    top = ymax + tolerance

    if left <= ox <= right and bottom <= oy <= top:
        return 0.0

    if vx == 0:
        if not left <= ox <= right:
            return None

        start = 0.0
        end = duration
    else:
        t1 = (left - ox) / vx
        t2 = (right - ox) / vx

        start = max(0.0, min(t1, t2))
        end = min(duration, max(t1, t2))

        if start > end:
            return None

    y_start = oy + vy * start + acceleration * start**2

    y_end = oy + vy * end + acceleration * end**2

    minimum_y = min(y_start, y_end)
    maximum_y = max(y_start, y_end)

    apex = vy / gravity

    if start < apex < end:
        y_apex = oy + vy * apex + acceleration * apex**2

        maximum_y = max(maximum_y, y_apex)

    if maximum_y < bottom or minimum_y > top:
        return None

    candidates = {0.0, duration}

    if vx != 0:
        candidates.add((xmin - ox) / vx)
        candidates.add((xmax - ox) / vx)

    candidates.update(_quadratic_roots(acceleration, vy, oy - ymin))

    candidates.update(_quadratic_roots(acceleration, vy, oy - ymax))

    for time in sorted(candidates):
        if not isfinite(time) or not 0 <= time <= duration:
            continue

        x = ox + vx * time

        if not left <= x <= right:
            continue

        y = oy + vy * time + acceleration * time**2

        if bottom <= y <= top:
            return time

    return None


def collide(
    projectile: Projectile,
    obstacle: CollisionBox,
    duration: float,
    radius: float = 0,
) -> Collision | None:
    _validate_query(duration, radius)

    bounds = obstacle.expanded(radius) if radius > 0 else obstacle

    time = _collision_time(
        projectile,
        bounds,
        duration,
    )

    if time is None:
        return None

    return Collision(
        obstacle=obstacle,
        time=time,
        position=projectile.position_at(time),
        velocity=projectile.velocity_at(time),
    )


def trajectory_bounds(
    projectile: Projectile,
    duration: float,
) -> CollisionBox:
    _validate_query(duration, 0)

    origin = projectile.origin
    end = projectile.position_at(duration)

    minimum_y = min(origin.y, end.y)
    maximum_y = max(origin.y, end.y)

    apex_time = projectile.velocity.y / projectile.gravity

    if 0 < apex_time < duration:
        maximum_y = max(
            maximum_y,
            projectile.position_at(apex_time).y,
        )

    return CollisionBox(
        "trajectory",
        Point(
            min(origin.x, end.x),
            minimum_y,
        ),
        Point(
            max(origin.x, end.x),
            maximum_y,
        ),
    )


def overlaps(
    first: CollisionBox,
    second: CollisionBox,
) -> bool:
    return (
        first.minimum.x <= second.maximum.x
        and first.maximum.x >= second.minimum.x
        and first.minimum.y <= second.maximum.y
        and first.maximum.y >= second.minimum.y
    )


def first_collision(
    projectile: Projectile,
    obstacles: Sequence[CollisionBox],
    duration: float,
    radius: float = 0,
    broad_phase: bool = True,
) -> Collision | None:
    _validate_query(duration, radius)

    bounds = (
        trajectory_bounds(
            projectile,
            duration,
        ).expanded(radius + 1e-8)
        if broad_phase
        else None
    )

    closest = None
    remaining = duration

    for obstacle in obstacles:
        if bounds is not None and not overlaps(
            bounds,
            obstacle,
        ):
            continue

        collision = collide(
            projectile,
            obstacle,
            remaining,
            radius,
        )

        if collision is None:
            continue

        if closest is None or collision.time < closest.time:
            closest = collision
            remaining = collision.time

    return closest


def all_collisions(
    projectile: Projectile,
    obstacles: Sequence[CollisionBox],
    duration: float,
    radius: float = 0,
) -> tuple[Collision, ...]:
    _validate_query(duration, radius)

    bounds = trajectory_bounds(
        projectile,
        duration,
    ).expanded(radius + 1e-8)

    collisions = []

    for obstacle in obstacles:
        if not overlaps(bounds, obstacle):
            continue

        collision = collide(
            projectile,
            obstacle,
            duration,
            radius,
        )

        if collision is not None:
            collisions.append(collision)

    return tuple(
        sorted(
            collisions,
            key=lambda item: item.time,
        )
    )


@dataclass(frozen=True, slots=True, init=False)
class CollisionScene:
    obstacles: tuple[CollisionBox, ...]
    expanded_obstacles: tuple[CollisionBox, ...]
    radius: float

    def __init__(
        self,
        obstacles: Sequence[CollisionBox],
        radius: float = 0,
    ):
        _validate_query(0, radius)

        original = tuple(obstacles)

        expanded = (
            tuple(box.expanded(radius) for box in original) if radius > 0 else original
        )

        object.__setattr__(self, "obstacles", original)
        object.__setattr__(self, "expanded_obstacles", expanded)
        object.__setattr__(self, "radius", radius)

    def first_collision(
        self,
        projectile: Projectile,
        duration: float,
        broad_phase: bool = True,
    ) -> Collision | None:
        _validate_query(duration, self.radius)

        if not self.obstacles:
            return None

        bounds = (
            trajectory_bounds(
                projectile,
                duration,
            ).expanded(self.radius + 1e-8)
            if broad_phase
            else None
        )

        closest_obstacle = None
        closest_time = duration

        for original, expanded in zip(
            self.obstacles,
            self.expanded_obstacles,
            strict=True,
        ):
            if bounds is not None and not overlaps(
                bounds,
                original,
            ):
                continue

            time = _collision_time(
                projectile,
                expanded,
                closest_time,
            )

            if time is None:
                continue

            if closest_obstacle is None or time < closest_time:
                closest_obstacle = original
                closest_time = time

        if closest_obstacle is None:
            return None

        return Collision(
            obstacle=closest_obstacle,
            time=closest_time,
            position=projectile.position_at(closest_time),
            velocity=projectile.velocity_at(closest_time),
        )
