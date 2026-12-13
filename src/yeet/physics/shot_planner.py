from collections.abc import Sequence
from dataclasses import dataclass
from math import cos, hypot, isfinite, radians, sin

import numpy as np

from yeet.physics.launch_model import LaunchModel
from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class PositionSample:
    pullback: Point
    position: Point


@dataclass(frozen=True, slots=True)
class LaunchPositionModel:
    coefficients_x: tuple[float, float, float]
    coefficients_y: tuple[float, float, float]
    saturation_distance: float

    def predict(self, pullback: Point) -> Point:
        distance = hypot(*pullback.as_tuple())

        scale = min(1.0, self.saturation_distance / distance) if distance > 0 else 1.0

        features = (
            pullback.x * scale,
            pullback.y * scale,
            1.0,
        )

        return Point(
            sum(
                a * b
                for a, b in zip(
                    self.coefficients_x,
                    features,
                    strict=True,
                )
            ),
            sum(
                a * b
                for a, b in zip(
                    self.coefficients_y,
                    features,
                    strict=True,
                )
            ),
        )


def fit_position_model(
    samples: Sequence[PositionSample],
    saturation_distance: float,
) -> LaunchPositionModel:
    if len(samples) < 3:
        raise ValueError("At least three samples are required")

    if not isfinite(saturation_distance) or saturation_distance <= 0:
        raise ValueError("Invalid saturation distance")

    features = []
    targets = []

    for sample in samples:
        distance = hypot(*sample.pullback.as_tuple())

        scale = min(1.0, saturation_distance / distance) if distance > 0 else 1.0

        features.append(
            [
                sample.pullback.x * scale,
                sample.pullback.y * scale,
                1.0,
            ]
        )

        targets.append(sample.position.as_tuple())

    coefficients, _, rank, _ = np.linalg.lstsq(
        np.asarray(features, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
        rcond=None,
    )

    if rank < 3:
        raise ValueError("Position model is underdetermined")

    return LaunchPositionModel(
        coefficients_x=tuple(float(value) for value in coefficients[:, 0]),
        coefficients_y=tuple(float(value) for value in coefficients[:, 1]),
        saturation_distance=saturation_distance,
    )


@dataclass(frozen=True, slots=True)
class ShotDomain:
    minimum_distance: float = 30
    maximum_distance: float = 90
    minimum_angle: float = 15
    maximum_angle: float = 75

    def __post_init__(self):
        values = (
            self.minimum_distance,
            self.maximum_distance,
            self.minimum_angle,
            self.maximum_angle,
        )

        if not all(isfinite(value) for value in values):
            raise ValueError("Domain must be finite")

        if not (0 < self.minimum_distance <= self.maximum_distance):
            raise ValueError("Invalid distance range")

        if not (-90 < self.minimum_angle <= self.maximum_angle < 90):
            raise ValueError("Invalid angle range")


@dataclass(frozen=True, slots=True)
class ShotPlan:
    target: Point
    pullback: Point
    distance: float
    angle: float
    projectile: Projectile
    flight_time: float
    impact: Point
    miss_distance: float


def evaluate_shot(
    target: Point,
    distance: float,
    angle: float,
    launch_model: LaunchModel,
    position_model: LaunchPositionModel,
    gravity: float,
) -> ShotPlan | None:
    theta = radians(angle)

    pullback = Point(
        distance * cos(theta),
        distance * sin(theta),
    )

    velocity = launch_model.predict(pullback)

    if velocity.x <= 0:
        return None

    origin = position_model.predict(pullback)

    time = (target.x - origin.x) / velocity.x

    if time <= 0:
        return None

    projectile = Projectile(
        origin,
        velocity,
        gravity,
    )

    impact = projectile.position_at(time)

    return ShotPlan(
        target=target,
        pullback=pullback,
        distance=distance,
        angle=angle,
        projectile=projectile,
        flight_time=time,
        impact=impact,
        miss_distance=impact.distance_to(target),
    )


def _grid(lower, upper, step):
    count = int((upper - lower) / step)

    values = [lower + index * step for index in range(count + 1)]

    if values[-1] < upper:
        values.append(upper)

    return values


def plan_shot(
    target: Point,
    launch_model: LaunchModel,
    position_model: LaunchPositionModel,
    gravity: float,
    domain: ShotDomain = ShotDomain(),
) -> ShotPlan:
    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Invalid gravity")

    if not all(isfinite(value) for value in target.as_tuple()):
        raise ValueError("Target must be finite")

    best = None

    def consider(distance, angle):
        nonlocal best

        candidate = evaluate_shot(
            target,
            distance,
            angle,
            launch_model,
            position_model,
            gravity,
        )

        if candidate is None:
            return

        if best is None or (
            candidate.miss_distance,
            candidate.flight_time,
        ) < (
            best.miss_distance,
            best.flight_time,
        ):
            best = candidate

    for distance in _grid(
        domain.minimum_distance,
        domain.maximum_distance,
        2,
    ):
        for angle in _grid(
            domain.minimum_angle,
            domain.maximum_angle,
            2,
        ):
            consider(distance, angle)

    if best is None:
        raise ValueError("No valid shot found")

    for step in (0.5, 0.1, 0.02, 0.005):
        center_distance = best.distance
        center_angle = best.angle

        for dx in range(-5, 6):
            distance = center_distance + dx * step

            if not (domain.minimum_distance <= distance <= domain.maximum_distance):
                continue

            for da in range(-5, 6):
                angle = center_angle + da * step

                if not (domain.minimum_angle <= angle <= domain.maximum_angle):
                    continue

                consider(distance, angle)

    return best
