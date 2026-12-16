from dataclasses import dataclass
from math import cos, hypot, isfinite, radians, sin

from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class TrajectoryIdentity:
    origin_x: float
    origin_y: float
    velocity_x: float
    velocity_y: float

    def equivalent(
        self,
        other,
        position_tolerance=1.5,
        velocity_tolerance=3.0,
    ):
        if not all(
            isfinite(value) and value >= 0
            for value in (
                position_tolerance,
                velocity_tolerance,
            )
        ):
            raise ValueError("Invalid trajectory tolerance")

        position_error = hypot(
            self.origin_x - other.origin_x,
            self.origin_y - other.origin_y,
        )

        velocity_error = hypot(
            self.velocity_x - other.velocity_x,
            self.velocity_y - other.velocity_y,
        )

        return (
            position_error <= position_tolerance
            and velocity_error <= velocity_tolerance
        )


def trajectory_identity(
    distance,
    angle,
    launch_model,
    position_model,
):
    if not isfinite(distance) or distance <= 0:
        raise ValueError("Invalid pullback distance")

    if not isfinite(angle):
        raise ValueError("Invalid pullback angle")

    theta = radians(angle)

    pullback = Point(
        distance * cos(theta),
        distance * sin(theta),
    )

    origin = position_model.predict(pullback)
    velocity = launch_model.predict(pullback)

    return TrajectoryIdentity(
        origin_x=origin.x,
        origin_y=origin.y,
        velocity_x=velocity.x,
        velocity_y=velocity.y,
    )


class TrajectoryMemory:
    def __init__(
        self,
        launch_model,
        position_model,
        parameters=(),
    ):
        self.launch_model = launch_model
        self.position_model = position_model

        self.identities = [
            self.identity(distance, angle) for distance, angle in parameters
        ]

    def identity(self, distance, angle):
        return trajectory_identity(
            distance,
            angle,
            self.launch_model,
            self.position_model,
        )

    def contains(self, distance, angle):
        identity = self.identity(distance, angle)

        return any(identity.equivalent(previous) for previous in self.identities)

    def add(self, distance, angle):
        identity = self.identity(distance, angle)

        self.identities.append(identity)
