from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import (
    atan2,
    cos,
    fsum,
    hypot,
    isfinite,
    sin,
    sqrt,
)

from yeet.world.geometry import Point


class LaunchModelKind(StrEnum):
    LINEAR = "linear"
    AXIS = "axis"
    SATURATING = "saturating"
    ROTATED = "rotated"


@dataclass(frozen=True, slots=True)
class LaunchSample:
    pullback: Point
    velocity: Point

    def __post_init__(self):
        values = (
            self.pullback.x,
            self.pullback.y,
            self.velocity.x,
            self.velocity.y,
        )

        if not all(isfinite(value) for value in values):
            raise ValueError("Sample must be finite")

        if hypot(*self.pullback.as_tuple()) <= 0:
            raise ValueError("Pullback must be nonzero")

    @property
    def distance(self) -> float:
        return hypot(*self.pullback.as_tuple())

    @property
    def speed(self) -> float:
        return hypot(*self.velocity.as_tuple())


@dataclass(frozen=True, slots=True)
class LaunchModel:
    kind: LaunchModelKind
    gain_x: float
    gain_y: float
    maximum_speed: float | None = None
    rotation: float = 0

    def __post_init__(self):
        if not all(
            isfinite(value) and value > 0 for value in (self.gain_x, self.gain_y)
        ):
            raise ValueError("Gains must be finite and positive")

        if self.maximum_speed is not None and (
            not isfinite(self.maximum_speed) or self.maximum_speed <= 0
        ):
            raise ValueError("Invalid maximum speed")

        if not isfinite(self.rotation):
            raise ValueError("Rotation must be finite")

    @property
    def saturation_distance(self) -> float | None:
        if self.maximum_speed is None:
            return None

        return self.maximum_speed / self.gain_x

    def predict(self, pullback: Point) -> Point:
        x = pullback.x * self.gain_x
        y = pullback.y * self.gain_y

        speed = hypot(x, y)

        if self.maximum_speed is not None and speed > self.maximum_speed:
            scale = self.maximum_speed / speed
            x *= scale
            y *= scale

        return Point(
            x * cos(self.rotation) - y * sin(self.rotation),
            x * sin(self.rotation) + y * cos(self.rotation),
        )

    def inverse(self, velocity: Point) -> Point:
        speed = hypot(*velocity.as_tuple())

        if self.maximum_speed is not None and speed > self.maximum_speed + 1e-9:
            raise ValueError("Requested velocity is unreachable")

        x = velocity.x * cos(self.rotation) + velocity.y * sin(self.rotation)

        y = -velocity.x * sin(self.rotation) + velocity.y * cos(self.rotation)

        return Point(
            x / self.gain_x,
            y / self.gain_y,
        )


@dataclass(frozen=True, slots=True)
class LaunchFit:
    model: LaunchModel
    samples: int
    rmse: float
    maximum_error: float


def velocity_rmse(
    model: LaunchModel,
    samples: Sequence[LaunchSample],
) -> float:
    if not samples:
        raise ValueError("Samples are required")

    errors = []

    for sample in samples:
        predicted = model.predict(sample.pullback)

        errors.append(
            hypot(
                predicted.x - sample.velocity.x,
                predicted.y - sample.velocity.y,
            )
        )

    return sqrt(fsum(error**2 for error in errors) / len(errors))


def _fit_linear(samples):
    numerator = fsum(
        sample.pullback.x * sample.velocity.x + sample.pullback.y * sample.velocity.y
        for sample in samples
    )

    denominator = fsum(sample.distance**2 for sample in samples)

    gain = numerator / denominator

    return LaunchModel(
        LaunchModelKind.LINEAR,
        gain,
        gain,
    )


def _fit_axis(samples):
    denominator_x = fsum(sample.pullback.x**2 for sample in samples)

    denominator_y = fsum(sample.pullback.y**2 for sample in samples)

    if denominator_x <= 0 or denominator_y <= 0:
        raise ValueError("Both pullback axes must vary")

    gain_x = (
        fsum(sample.pullback.x * sample.velocity.x for sample in samples)
        / denominator_x
    )

    gain_y = (
        fsum(sample.pullback.y * sample.velocity.y for sample in samples)
        / denominator_y
    )

    return LaunchModel(
        LaunchModelKind.AXIS,
        gain_x,
        gain_y,
    )


def _fit_saturating(
    samples,
    kind,
    grid_size,
):
    distances = tuple(sample.distance for sample in samples)

    minimum = min(distances)
    maximum = max(distances)

    if maximum - minimum <= 1e-9:
        raise ValueError("Multiple pullback distances are required")

    directions = tuple(
        Point(
            sample.pullback.x / distance,
            sample.pullback.y / distance,
        )
        for sample, distance in zip(
            samples,
            distances,
            strict=True,
        )
    )

    best_model = None
    best_loss = float("inf")

    for index in range(grid_size + 1):
        threshold = minimum + (maximum - minimum) * index / grid_size

        effective = tuple(min(distance, threshold) for distance in distances)

        dot = fsum(
            distance
            * (direction.x * sample.velocity.x + direction.y * sample.velocity.y)
            for sample, direction, distance in zip(
                samples,
                directions,
                effective,
                strict=True,
            )
        )

        cross = fsum(
            distance
            * (direction.x * sample.velocity.y - direction.y * sample.velocity.x)
            for sample, direction, distance in zip(
                samples,
                directions,
                effective,
                strict=True,
            )
        )

        denominator = fsum(distance**2 for distance in effective)

        if kind == LaunchModelKind.ROTATED:
            rotation = atan2(cross, dot)
            gain = hypot(dot, cross) / denominator
        else:
            rotation = 0.0
            gain = dot / denominator

        if gain <= 0:
            continue

        model = LaunchModel(
            kind=kind,
            gain_x=gain,
            gain_y=gain,
            maximum_speed=gain * threshold,
            rotation=rotation,
        )

        loss = velocity_rmse(model, samples)

        if loss < best_loss:
            best_loss = loss
            best_model = model

    if best_model is None:
        raise ValueError("No valid saturation model")

    return best_model


def fit_launch_model(
    samples: Sequence[LaunchSample],
    kind: LaunchModelKind = LaunchModelKind.ROTATED,
    grid_size: int = 600,
) -> LaunchFit:
    if len(samples) < 2:
        raise ValueError("At least two samples are required")

    if grid_size < 1:
        raise ValueError("Grid size must be positive")

    kind = LaunchModelKind(kind)

    if kind == LaunchModelKind.LINEAR:
        model = _fit_linear(samples)

    elif kind == LaunchModelKind.AXIS:
        model = _fit_axis(samples)

    else:
        model = _fit_saturating(
            samples,
            kind,
            grid_size,
        )

    errors = []

    for sample in samples:
        predicted = model.predict(sample.pullback)

        errors.append(
            hypot(
                predicted.x - sample.velocity.x,
                predicted.y - sample.velocity.y,
            )
        )

    return LaunchFit(
        model=model,
        samples=len(samples),
        rmse=sqrt(fsum(error**2 for error in errors) / len(errors)),
        maximum_error=max(errors),
    )
