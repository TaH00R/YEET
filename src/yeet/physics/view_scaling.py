from dataclasses import dataclass, replace
from math import isfinite

from yeet.physics.launch_model import LaunchModel
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotDomain,
)


@dataclass(frozen=True, slots=True)
class ScaledPhysics:
    launch_model: LaunchModel
    position_model: LaunchPositionModel
    domain: ShotDomain
    gravity: float
    scale: float


def scale_physics(
    launch_model: LaunchModel,
    position_model: LaunchPositionModel,
    domain: ShotDomain,
    gravity: float,
    scale: float,
) -> ScaledPhysics:
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Invalid camera scale")

    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Invalid gravity")

    maximum_speed = launch_model.maximum_speed

    scaled_launch = replace(
        launch_model,
        maximum_speed=(maximum_speed * scale if maximum_speed is not None else None),
    )

    ax, bx, cx = position_model.coefficients_x
    ay, by, cy = position_model.coefficients_y

    scaled_position = replace(
        position_model,
        coefficients_x=(ax, bx, cx * scale),
        coefficients_y=(ay, by, cy * scale),
        saturation_distance=(position_model.saturation_distance * scale),
    )

    scaled_domain = replace(
        domain,
        minimum_distance=domain.minimum_distance * scale,
        maximum_distance=domain.maximum_distance * scale,
    )

    return ScaledPhysics(
        launch_model=scaled_launch,
        position_model=scaled_position,
        domain=scaled_domain,
        gravity=gravity * scale,
        scale=scale,
    )
