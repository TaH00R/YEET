from dataclasses import dataclass
from math import isfinite, sqrt

from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class KalmanConfig:
    measurement_variance: float = 25.0
    acceleration_variance: float = 1.0
    initial_position_variance: float = 25.0
    initial_velocity_variance: float = 100.0

    def __post_init__(self) -> None:
        values = (
            self.measurement_variance,
            self.acceleration_variance,
            self.initial_position_variance,
            self.initial_velocity_variance,
        )

        if any(not isfinite(v) or v < 0 for v in values):
            raise ValueError("Invalid variance")

        if self.measurement_variance <= 0:
            raise ValueError("Measurement variance must be positive")


@dataclass(frozen=True, slots=True)
class AxisState:
    position: float
    velocity: float
    position_variance: float
    covariance: float
    velocity_variance: float

    @property
    def position_std(self) -> float:
        return sqrt(max(0.0, self.position_variance))

    @property
    def velocity_std(self) -> float:
        return sqrt(max(0.0, self.velocity_variance))


@dataclass(frozen=True, slots=True)
class AxisCorrection:
    state: AxisState
    innovation: float
    innovation_variance: float
    position_gain: float
    velocity_gain: float

    @property
    def normalized_innovation(self) -> float:
        return self.innovation / sqrt(self.innovation_variance)


def initialize_axis(
    position: float,
    config: KalmanConfig = KalmanConfig(),
    velocity: float = 0.0,
) -> AxisState:
    if not isfinite(position) or not isfinite(velocity):
        raise ValueError("Invalid initial state")

    return AxisState(
        position=position,
        velocity=velocity,
        position_variance=config.initial_position_variance,
        covariance=0.0,
        velocity_variance=config.initial_velocity_variance,
    )


def predict_axis(
    state: AxisState,
    dt: float,
    acceleration_variance: float,
) -> AxisState:
    if not isfinite(dt) or dt <= 0:
        raise ValueError("Invalid timestep")

    if not isfinite(acceleration_variance) or acceleration_variance < 0:
        raise ValueError("Invalid acceleration variance")

    a = state.position_variance
    b = state.covariance
    c = state.velocity_variance
    q = acceleration_variance

    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2

    return AxisState(
        position=state.position + state.velocity * dt,
        velocity=state.velocity,
        position_variance=(a + 2.0 * b * dt + c * dt2 + q * dt4 / 4.0),
        covariance=(b + c * dt + q * dt3 / 2.0),
        velocity_variance=c + q * dt2,
    )


def correct_axis(
    state: AxisState,
    measurement: float,
    measurement_variance: float,
) -> AxisCorrection:
    if not isfinite(measurement):
        raise ValueError("Invalid measurement")

    if not isfinite(measurement_variance) or measurement_variance <= 0:
        raise ValueError("Invalid measurement variance")

    a = state.position_variance
    b = state.covariance
    c = state.velocity_variance
    r = measurement_variance

    innovation = measurement - state.position
    innovation_variance = a + r

    kp = a / innovation_variance
    kv = b / innovation_variance

    remaining = 1.0 - kp

    updated = AxisState(
        position=state.position + kp * innovation,
        velocity=state.velocity + kv * innovation,
        position_variance=(remaining * remaining * a + kp * kp * r),
        covariance=(remaining * (b - kv * a) + kp * kv * r),
        velocity_variance=(c - 2.0 * kv * b + kv * kv * a + kv * kv * r),
    )

    return AxisCorrection(
        state=updated,
        innovation=innovation,
        innovation_variance=innovation_variance,
        position_gain=kp,
        velocity_gain=kv,
    )


@dataclass(frozen=True, slots=True)
class MotionState:
    x: AxisState
    y: AxisState

    @property
    def position(self) -> Point:
        return Point(
            self.x.position,
            self.y.position,
        )

    @property
    def velocity(self) -> Point:
        return Point(
            self.x.velocity,
            self.y.velocity,
        )

    @property
    def position_uncertainty(self) -> float:
        return sqrt(
            max(
                0.0,
                self.x.position_variance + self.y.position_variance,
            )
        )


@dataclass(frozen=True, slots=True)
class MotionCorrection:
    state: MotionState
    x: AxisCorrection
    y: AxisCorrection

    @property
    def innovation_distance(self) -> float:
        return sqrt(self.x.normalized_innovation**2 + self.y.normalized_innovation**2)


class KalmanFilter:
    def __init__(
        self,
        config: KalmanConfig = KalmanConfig(),
    ) -> None:
        self.config = config

    def initialize(
        self,
        position: Point,
        velocity: Point | None = None,
    ) -> MotionState:
        if velocity is None:
            velocity = Point(0.0, 0.0)

        return MotionState(
            x=initialize_axis(
                position.x,
                self.config,
                velocity.x,
            ),
            y=initialize_axis(
                position.y,
                self.config,
                velocity.y,
            ),
        )

    def predict(
        self,
        state: MotionState,
        dt: float = 1.0,
    ) -> MotionState:
        q = self.config.acceleration_variance

        return MotionState(
            x=predict_axis(state.x, dt, q),
            y=predict_axis(state.y, dt, q),
        )

    def correct(
        self,
        state: MotionState,
        measurement: Point,
        measurement_variance: float | None = None,
    ) -> MotionCorrection:
        r = (
            self.config.measurement_variance
            if measurement_variance is None
            else measurement_variance
        )

        x = correct_axis(
            state.x,
            measurement.x,
            r,
        )

        y = correct_axis(
            state.y,
            measurement.y,
            r,
        )

        return MotionCorrection(
            state=MotionState(x.state, y.state),
            x=x,
            y=y,
        )

    def step(
        self,
        state: MotionState,
        measurement: Point | None,
        dt: float = 1.0,
    ) -> MotionState:
        predicted = self.predict(state, dt)

        if measurement is None:
            return predicted

        return self.correct(
            predicted,
            measurement,
        ).state
