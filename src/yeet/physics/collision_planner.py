from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from yeet.physics.collision import (
    Collision,
    CollisionBox,
    CollisionScene,
    first_collision,
)
from yeet.physics.launch_model import LaunchModel
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotPlan,
    evaluate_shot,
)
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class CollisionAwareShot:
    plan: ShotPlan
    collision: Collision | None

    @property
    def blocked(self) -> bool:
        return self.collision is not None

    @property
    def effective_flight_time(self) -> float:
        if self.collision is not None:
            return self.collision.time

        return self.plan.flight_time

    @property
    def effective_impact(self) -> Point:
        if self.collision is not None:
            return self.collision.position

        return self.plan.impact

    @property
    def effective_miss(self) -> float:
        return self.effective_impact.distance_to(self.plan.target)


def evaluate_collision_aware_shot(
    target: Point,
    distance: float,
    angle: float,
    launch_model: LaunchModel,
    position_model: LaunchPositionModel,
    gravity: float,
    obstacles: Sequence[CollisionBox],
    radius: float = 0,
    *,
    scene: CollisionScene | None = None,
) -> CollisionAwareShot | None:
    if not isfinite(radius) or radius < 0:
        raise ValueError("Invalid bird radius")

    if scene is not None and scene.radius != radius:
        raise ValueError("Collision scene radius mismatch")

    if scene is not None and obstacles:
        raise ValueError("Provide obstacles or a prepared scene, not both")

    plan = evaluate_shot(
        target,
        distance,
        angle,
        launch_model,
        position_model,
        gravity,
    )

    if plan is None:
        return None

    if scene is None:
        collision = first_collision(
            plan.projectile,
            obstacles,
            plan.flight_time,
            radius,
        )
    else:
        collision = scene.first_collision(
            plan.projectile,
            plan.flight_time,
        )

    return CollisionAwareShot(
        plan=plan,
        collision=collision,
    )
