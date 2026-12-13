from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class MotionState:
    time: float
    position: Point
    velocity: Point

    def __post_init__(self) -> None:
        if not isfinite(self.time) or self.time < 0:
            raise ValueError("Time must be finite and nonnegative")


Acceleration = Callable[[MotionState], Point]


class IntegrationMethod(StrEnum):
    EULER = "euler"
    SEMI_IMPLICIT = "semi_implicit"
    RK4 = "rk4"


def constant_gravity(gravity: float) -> Acceleration:
    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Gravity must be finite and positive")

    acceleration = Point(0.0, -gravity)

    def evaluate(state: MotionState) -> Point:
        return acceleration

    return evaluate


def _advance(
    point: Point,
    derivative: Point,
    dt: float,
) -> Point:
    return Point(
        point.x + derivative.x * dt,
        point.y + derivative.y * dt,
    )


def _shift(
    state: MotionState,
    velocity: Point,
    acceleration: Point,
    dt: float,
) -> MotionState:
    return MotionState(
        time=state.time + dt,
        position=_advance(state.position, velocity, dt),
        velocity=_advance(state.velocity, acceleration, dt),
    )


def _weighted(
    k1: Point,
    k2: Point,
    k3: Point,
    k4: Point,
) -> Point:
    return Point(
        (k1.x + 2 * k2.x + 2 * k3.x + k4.x) / 6,
        (k1.y + 2 * k2.y + 2 * k3.y + k4.y) / 6,
    )


def _euler(
    state: MotionState,
    acceleration: Acceleration,
    dt: float,
) -> MotionState:
    return _shift(
        state,
        state.velocity,
        acceleration(state),
        dt,
    )


def _semi_implicit(
    state: MotionState,
    acceleration: Acceleration,
    dt: float,
) -> MotionState:
    velocity = _advance(
        state.velocity,
        acceleration(state),
        dt,
    )

    return MotionState(
        time=state.time + dt,
        position=_advance(state.position, velocity, dt),
        velocity=velocity,
    )


def _rk4(
    state: MotionState,
    acceleration: Acceleration,
    dt: float,
) -> MotionState:
    v1 = state.velocity
    a1 = acceleration(state)

    s2 = _shift(state, v1, a1, dt / 2)
    v2 = s2.velocity
    a2 = acceleration(s2)

    s3 = _shift(state, v2, a2, dt / 2)
    v3 = s3.velocity
    a3 = acceleration(s3)

    s4 = _shift(state, v3, a3, dt)
    v4 = s4.velocity
    a4 = acceleration(s4)

    return _shift(
        state,
        _weighted(v1, v2, v3, v4),
        _weighted(a1, a2, a3, a4),
        dt,
    )


def integrate_step(
    state: MotionState,
    acceleration: Acceleration,
    dt: float,
    method: IntegrationMethod = IntegrationMethod.RK4,
) -> MotionState:
    if not isfinite(dt) or dt <= 0:
        raise ValueError("Time step must be finite and positive")

    match method:
        case IntegrationMethod.EULER:
            return _euler(state, acceleration, dt)

        case IntegrationMethod.SEMI_IMPLICIT:
            return _semi_implicit(state, acceleration, dt)

        case IntegrationMethod.RK4:
            return _rk4(state, acceleration, dt)

        case _:
            raise ValueError(f"Unknown integration method: {method}")


def integrate(
    initial: MotionState,
    acceleration: Acceleration,
    duration: float,
    steps: int,
    method: IntegrationMethod = IntegrationMethod.RK4,
) -> tuple[MotionState, ...]:
    if not isfinite(duration) or duration < 0:
        raise ValueError("Duration must be finite and nonnegative")

    if not isinstance(steps, int) or isinstance(steps, bool):
        raise TypeError("Step count must be an integer")

    if steps < 1:
        raise ValueError("At least one step is required")

    method = IntegrationMethod(method)

    if duration == 0:
        return (initial,)

    dt = duration / steps
    states = [initial]
    state = initial

    for _ in range(steps):
        state = integrate_step(
            state,
            acceleration,
            dt,
            method,
        )
        states.append(state)

    return tuple(states)
