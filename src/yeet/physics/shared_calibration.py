from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, hypot, isfinite, sqrt

from yeet.physics.calibration import (
    CalibrationResult,
    TrajectoryObservation,
)
from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class SharedCalibrationResult:
    gravity: float
    flights: tuple[CalibrationResult, ...]
    weights: tuple[float, ...]
    observations: int
    rmse: float
    maximum_error: float


def _prepare(
    observations: Sequence[TrajectoryObservation],
    minimum: int,
) -> tuple[TrajectoryObservation, ...]:
    if len(observations) < minimum:
        raise ValueError(f"At least {minimum} observations are required")

    ordered = tuple(sorted(observations, key=lambda item: item.time))

    if len({item.time for item in ordered}) < minimum:
        raise ValueError("Insufficient distinct timestamps")

    return ordered


def _center(values):
    mean = fsum(values) / len(values)

    return mean, tuple(value - mean for value in values)


def _dot(left, right):
    return fsum(a * b for a, b in zip(left, right, strict=True))


def _fit_line(times, values):
    mean_t, centered_t = _center(times)
    mean_v, centered_v = _center(values)

    variance = _dot(centered_t, centered_t)

    if variance <= 0:
        raise ValueError("Insufficient temporal variation")

    slope = _dot(centered_t, centered_v) / variance
    intercept = mean_v - slope * mean_t

    return intercept, slope


def fit_fixed_gravity(
    observations: Sequence[TrajectoryObservation],
    gravity: float,
) -> CalibrationResult:
    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Gravity must be finite and positive")

    ordered = _prepare(observations, 2)

    reference = ordered[0].time
    duration = ordered[-1].time - reference

    times = tuple((item.time - reference) / duration for item in ordered)

    xs = tuple(item.position.x for item in ordered)
    ys = tuple(item.position.y for item in ordered)

    corrected_y = tuple(
        y + 0.5 * gravity * (time * duration) ** 2
        for time, y in zip(times, ys, strict=True)
    )

    x0, vx = _fit_line(times, xs)
    y0, vy = _fit_line(times, corrected_y)

    projectile = Projectile(
        Point(x0, y0),
        Point(vx / duration, vy / duration),
        gravity,
    )

    errors = []

    for item in ordered:
        predicted = projectile.position_at(item.time - reference)

        errors.append(
            hypot(
                predicted.x - item.position.x,
                predicted.y - item.position.y,
            )
        )

    residual = fsum(error**2 for error in errors)

    _, centered_x = _center(xs)
    _, centered_y = _center(ys)

    total = _dot(centered_x, centered_x) + _dot(centered_y, centered_y)

    r_squared = 1 - residual / total if total > 0 else float(residual == 0)

    return CalibrationResult(
        projectile=projectile,
        reference_time=reference,
        observations=len(ordered),
        duration=duration,
        rmse=sqrt(residual / len(ordered)),
        maximum_error=max(errors),
        r_squared=r_squared,
    )


def _gravity_terms(observations):
    reference = observations[0].time
    duration = observations[-1].time - reference

    times = tuple((item.time - reference) / duration for item in observations)

    ys = tuple(item.position.y for item in observations)

    _, centered_t = _center(times)
    _, centered_y = _center(ys)

    quadratic = tuple(-0.5 * (time * duration) ** 2 for time in times)

    _, centered_q = _center(quadratic)

    variance_t = _dot(centered_t, centered_t)

    projection = _dot(centered_t, centered_q) / variance_t

    residual_q = tuple(
        q - projection * t
        for t, q in zip(
            centered_t,
            centered_q,
            strict=True,
        )
    )

    numerator = _dot(residual_q, centered_y)
    denominator = _dot(residual_q, residual_q)

    return numerator, denominator


def fit_shared_gravity(
    flights: Sequence[Sequence[TrajectoryObservation]],
) -> SharedCalibrationResult:
    if not flights:
        raise ValueError("At least one flight is required")

    prepared = tuple(_prepare(flight, 3) for flight in flights)

    terms = tuple(_gravity_terms(flight) for flight in prepared)

    numerator = fsum(term[0] for term in terms)
    denominator = fsum(term[1] for term in terms)

    if denominator <= 0 or not isfinite(denominator):
        raise ValueError("Gravity is not identifiable")

    gravity = numerator / denominator

    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Estimated gravity must be positive")

    results = tuple(fit_fixed_gravity(flight, gravity) for flight in prepared)

    weights = tuple(term[1] / denominator for term in terms)

    count = sum(result.observations for result in results)

    residual = fsum(result.rmse**2 * result.observations for result in results)

    return SharedCalibrationResult(
        gravity=gravity,
        flights=results,
        weights=weights,
        observations=count,
        rmse=sqrt(residual / count),
        maximum_error=max(result.maximum_error for result in results),
    )
