from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, hypot, isfinite, sqrt

from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class TrajectoryObservation:
    time: float
    position: Point

    def __post_init__(self) -> None:
        if not isfinite(self.time) or self.time < 0:
            raise ValueError("Time must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    projectile: Projectile
    reference_time: float
    observations: int
    duration: float
    rmse: float
    maximum_error: float
    r_squared: float

    def position_at(self, time: float) -> Point:
        return self.projectile.position_at(time - self.reference_time)

    @property
    def gravity(self) -> float:
        return self.projectile.gravity

    @property
    def launch_speed(self) -> float:
        velocity = self.projectile.velocity
        return hypot(velocity.x, velocity.y)


def _mean(values: Sequence[float]) -> float:
    return fsum(values) / len(values)


def _dot(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    return fsum(a * b for a, b in zip(left, right, strict=True))


def _center(
    values: Sequence[float],
) -> tuple[float, tuple[float, ...]]:
    mean = _mean(values)

    return mean, tuple(value - mean for value in values)


def fit_projectile(
    observations: Sequence[TrajectoryObservation],
) -> CalibrationResult:
    if len(observations) < 3:
        raise ValueError("At least three observations are required")

    ordered = sorted(
        observations,
        key=lambda observation: observation.time,
    )

    reference_time = ordered[0].time
    duration = ordered[-1].time - reference_time

    if duration <= 0:
        raise ValueError("Observation duration must be positive")

    times = tuple(
        (observation.time - reference_time) / duration for observation in ordered
    )

    if len(set(times)) < 3:
        raise ValueError("At least three distinct times are required")

    xs = tuple(observation.position.x for observation in ordered)

    ys = tuple(observation.position.y for observation in ordered)

    mean_t, centered_t = _center(times)
    mean_x, centered_x = _center(xs)
    mean_y, centered_y = _center(ys)

    variance_t = _dot(centered_t, centered_t)

    if variance_t <= 1e-15:
        raise ValueError("Insufficient temporal variation")

    x_linear = (
        _dot(
            centered_t,
            centered_x,
        )
        / variance_t
    )

    x_intercept = mean_x - x_linear * mean_t

    squared_times = tuple(time**2 for time in times)

    mean_t2, centered_t2 = _center(squared_times)

    projection = (
        _dot(
            centered_t,
            centered_t2,
        )
        / variance_t
    )

    quadratic_basis = tuple(
        t2 - projection * t
        for t, t2 in zip(
            centered_t,
            centered_t2,
            strict=True,
        )
    )

    variance_quadratic = _dot(
        quadratic_basis,
        quadratic_basis,
    )

    if variance_quadratic <= 1e-15:
        raise ValueError("Degenerate quadratic regression")

    y_quadratic = (
        _dot(
            quadratic_basis,
            centered_y,
        )
        / variance_quadratic
    )

    y_linear = _dot(centered_t, centered_y) / variance_t - y_quadratic * projection

    y_intercept = mean_y - y_linear * mean_t - y_quadratic * mean_t2

    gravity = -2 * y_quadratic / duration**2

    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Estimated gravity must be positive")

    projectile = Projectile(
        origin=Point(
            x_intercept,
            y_intercept,
        ),
        velocity=Point(
            x_linear / duration,
            y_linear / duration,
        ),
        gravity=gravity,
    )

    errors = []

    for observation in ordered:
        predicted = projectile.position_at(observation.time - reference_time)

        errors.append(
            hypot(
                predicted.x - observation.position.x,
                predicted.y - observation.position.y,
            )
        )

    residual_sum = fsum(error**2 for error in errors)

    total_sum = _dot(centered_x, centered_x) + _dot(centered_y, centered_y)

    r_squared = (
        1 - residual_sum / total_sum if total_sum > 0 else float(residual_sum == 0)
    )

    return CalibrationResult(
        projectile=projectile,
        reference_time=reference_time,
        observations=len(ordered),
        duration=duration,
        rmse=sqrt(residual_sum / len(ordered)),
        maximum_error=max(errors),
        r_squared=r_squared,
    )
