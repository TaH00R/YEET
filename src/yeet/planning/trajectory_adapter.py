from math import hypot

from yeet.physics.collision import CollisionScene
from yeet.physics.collision_planner import CollisionAwareShot
from yeet.planning.candidate import ShotCandidate
from yeet.planning.path_risk import grazes_obstacle


def trajectory_to_candidate(
    candidate_id: int,
    trajectory: CollisionAwareShot,
    scene: CollisionScene,
    projectile_mass: float,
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
    )
