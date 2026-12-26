from math import cos, hypot, radians, sin, sqrt

from yeet.physics.collision import CollisionScene
from yeet.physics.collision_planner import CollisionAwareShot
from yeet.physics.projectile import Projectile
from yeet.planning.candidate import ShotCandidate
from yeet.planning.path_risk import grazes_obstacle
from yeet.world.geometry import Point


def trajectory_to_candidate(
    candidate_id: int,
    trajectory: CollisionAwareShot,
    scene: CollisionScene,
    projectile_mass: float,
    breach=None,
) -> ShotCandidate:
    plan = trajectory.plan

    collision = scene.first_collision(
        plan.projectile,
        plan.flight_time,
    )

    if collision is not None:
        target_id = int(collision.obstacle.identifier)

        impact_speed = hypot(
            collision.velocity.x,
            collision.velocity.y,
        )

        flight_time = collision.time
    else:
        target_id = None

        velocity = plan.projectile.velocity

        impact_speed = hypot(
            velocity.x,
            velocity.y - plan.projectile.gravity * plan.flight_time,
        )

        flight_time = plan.flight_time

    return ShotCandidate(
        candidate_id=candidate_id,
        pullback_distance=plan.distance,
        pullback_angle=plan.angle,
        projectile_mass=projectile_mass,
        impact_speed=impact_speed,
        flight_time=flight_time,
        target_id=target_id,
        grazing=(
            collision is not None
            and grazes_obstacle(plan.projectile, scene, flight_time)
        ),
        breach_cost=breach.cost(plan.projectile) if breach is not None else None,
    )


def launch_candidate(
    candidate_id,
    distance,
    angle,
    launch_model,
    position_model,
    gravity,
    scene,
    ground,
    projectile_mass,
    breach=None,
) -> ShotCandidate | None:
    theta = radians(angle)
    pullback = Point(distance * cos(theta), distance * sin(theta))

    origin = position_model.predict(pullback)
    velocity = launch_model.predict(pullback)
    discriminant = velocity.y**2 + 2 * gravity * (origin.y - ground)

    if velocity.x <= 0 or discriminant <= 0:
        return None

    duration = (velocity.y + sqrt(discriminant)) / gravity

    if duration <= 0:
        return None

    projectile = Projectile(origin, velocity, gravity)
    collision = scene.first_collision(projectile, duration)

    if collision is None or int(collision.obstacle.identifier) < 0:
        return None

    return ShotCandidate(
        candidate_id=candidate_id,
        pullback_distance=distance,
        pullback_angle=angle,
        projectile_mass=projectile_mass,
        impact_speed=collision.speed,
        flight_time=collision.time,
        target_id=int(collision.obstacle.identifier),
        grazing=grazes_obstacle(projectile, scene, collision.time),
        breach_cost=breach.cost(projectile) if breach is not None else None,
    )
