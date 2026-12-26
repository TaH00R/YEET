from dataclasses import dataclass
from math import isfinite

from yeet.physics.collision import CollisionBox, CollisionScene
from yeet.physics.collision_coordinates import to_collision_box
from yeet.physics.collision_planner import CollisionAwareShot
from yeet.physics.launch_model import LaunchModel
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotDomain,
)
from yeet.physics.support_graph import SupportGraph
from yeet.physics.trajectory_search import (
    SearchConfig,
    search_trajectories,
)
from yeet.planning.breach import BreachField, propose_breach_launches
from yeet.planning.candidate import ShotCandidate
from yeet.planning.evaluation import (
    DEFAULT_EVALUATION_CONFIG,
    EvaluationConfig,
    ShotEvaluation,
)
from yeet.planning.path_risk import (
    grazes_obstacle,
    penetrated_blocks,
    without_blocks,
)
from yeet.planning.ranking import RankingResult, rank_shots
from yeet.planning.trajectory_adapter import (
    launch_candidate,
    trajectory_to_candidate,
)
from yeet.world.entities import Pig
from yeet.world.geometry import SlingshotCoordinates

DEFAULT_SEARCH_CONFIG = SearchConfig(
    coarse_step=4.0,
    refinement_steps=(1.0, 0.2),
    beam_width=5,
    max_results=5,
)


@dataclass(frozen=True, slots=True)
class PlanningResult:
    ranking: RankingResult
    searched_targets: int
    reachable_targets: int
    evaluated_trajectories: int
    blocked_trajectories: int
    generated_candidates: int

    @property
    def best(self) -> ShotEvaluation | None:
        return self.ranking.best

    @property
    def productive(self) -> bool:
        return self.best is not None and self.best.reward > 0


def plan_level(
    graph: SupportGraph,
    coordinates: SlingshotCoordinates,
    launch_model: LaunchModel,
    position_model: LaunchPositionModel,
    gravity: float,
    ground_y: float,
    projectile_mass: float,
    radius: float = 0,
    domain: ShotDomain | None = None,
    search_config: SearchConfig = DEFAULT_SEARCH_CONFIG,
    evaluation_config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
    breakable: frozenset[int] = frozenset(),
    breach: BreachField | None = None,
    terrain: tuple[CollisionBox, ...] = (),
) -> PlanningResult:
    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Invalid gravity")

    if not isfinite(ground_y):
        raise ValueError("Invalid ground position")

    if not isfinite(radius) or radius < 0:
        raise ValueError("Invalid bird radius")

    if not isfinite(projectile_mass) or projectile_mass <= 0:
        raise ValueError("Invalid projectile mass")

    boxes = {
        identifier: to_collision_box(
            str(identifier),
            entity.bbox,
            coordinates,
        )
        for identifier, entity in sorted(graph.entities.items())
    }

    scene = CollisionScene(
        (*boxes.values(), *terrain),
        radius,
    )

    def is_clear(trajectory: CollisionAwareShot) -> bool:
        projectile = trajectory.plan.projectile
        contact = scene.first_collision(projectile, trajectory.plan.flight_time)

        return contact is not None and not grazes_obstacle(
            projectile,
            scene,
            contact.time,
        )

    candidates: list[ShotCandidate] = []

    seen: set[tuple[float, float]] = set()

    searched_targets = 0
    reachable_targets = 0
    evaluated_trajectories = 0
    blocked_trajectories = 0

    for identifier, entity in sorted(graph.entities.items()):
        if identifier in graph.indestructible:
            continue

        searched_targets += 1

        target = coordinates.to_relative(entity.bbox.center)

        obstacles = tuple(
            box
            for obstacle_id, box in boxes.items()
            if obstacle_id != identifier
            and not (isinstance(entity, Pig) and obstacle_id in breakable)
        )
        obstacles += terrain

        result = search_trajectories(
            target=target,
            launch_model=launch_model,
            position_model=position_model,
            gravity=gravity,
            obstacles=obstacles,
            radius=radius,
            domain=domain,
            config=search_config,
            is_clear=is_clear if isinstance(entity, Pig) else None,
            clear_tolerance=min(entity.bbox.width, entity.bbox.height) / 2,
        )

        evaluated_trajectories += result.evaluated
        blocked_trajectories += result.blocked

        if result.reachable:
            reachable_targets += 1

        for trajectory in result.candidates:
            key = (
                round(trajectory.plan.distance, 10),
                round(trajectory.plan.angle, 10),
            )

            if key in seen:
                continue

            seen.add(key)

            penetrated = (
                penetrated_blocks(
                    trajectory.plan.projectile,
                    scene,
                    trajectory.plan.flight_time,
                    breakable,
                )
                if isinstance(entity, Pig)
                else frozenset()
            )

            candidate = trajectory_to_candidate(
                candidate_id=len(candidates),
                trajectory=trajectory,
                scene=without_blocks(scene, penetrated),
                projectile_mass=projectile_mass,
                breach=breach,
            )

            if not candidate.has_target or candidate.target_id < 0:
                continue

            candidates.append(candidate)

    if breach is not None:
        for distance, angle in propose_breach_launches(
            breach,
            launch_model,
            position_model,
            gravity,
            domain,
        ):
            key = (round(distance, 10), round(angle, 10))

            if key in seen:
                continue

            seen.add(key)

            candidate = launch_candidate(
                len(candidates),
                distance,
                angle,
                launch_model,
                position_model,
                gravity,
                scene,
                coordinates.origin.y - ground_y,
                projectile_mass,
                breach,
            )

            if candidate is not None and candidate.target_id not in (
                graph.indestructible
            ):
                candidates.append(candidate)

    ranking = rank_shots(
        graph=graph,
        candidates=candidates,
        ground_y=ground_y,
        gravity=gravity,
        config=evaluation_config,
    )

    return PlanningResult(
        ranking=ranking,
        searched_targets=searched_targets,
        reachable_targets=reachable_targets,
        evaluated_trajectories=evaluated_trajectories,
        blocked_trajectories=blocked_trajectories,
        generated_candidates=len(candidates),
    )
