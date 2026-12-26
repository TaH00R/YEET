from dataclasses import dataclass
from math import isfinite, sqrt

from yeet.physics.ability_prediction import (
    AbilityPrediction,
    AreaEffect,
)
from yeet.physics.collision import Collision, CollisionScene
from yeet.physics.collision_coordinates import to_collision_box
from yeet.physics.destruction import simulate_destruction
from yeet.physics.projectile import Projectile
from yeet.physics.support_graph import SupportGraph
from yeet.physics.trajectory import Trajectory
from yeet.planning.breach import breach_bonus
from yeet.planning.evaluation import (
    DEFAULT_EVALUATION_CONFIG,
    EvaluationConfig,
)
from yeet.world.entities import Pig
from yeet.world.geometry import Point, SlingshotCoordinates


@dataclass(frozen=True, slots=True)
class FlightImpact:
    branch: str
    collision: Collision
    time: float
    mass: float

    @property
    def target_id(self) -> int:
        return int(self.collision.obstacle.identifier)

    @property
    def speed(self) -> float:
        return self.collision.speed


@dataclass(frozen=True, slots=True)
class FlightTermination:
    time: float
    collision: Collision | None
    grounded: bool


@dataclass(frozen=True, slots=True)
class AbilityEvaluation:
    prediction: AbilityPrediction
    activation_reached: bool
    blocked_before_activation: bool
    impacts: tuple[FlightImpact, ...]
    effects: tuple[AreaEffect, ...]
    area_influence: tuple[tuple[int, float], ...]
    eliminated_pigs: frozenset[int]
    destroyed_blocks: frozenset[int]
    fallen_pigs: frozenset[int]
    fallen_blocks: frozenset[int]
    remaining_pigs: int
    flight_time: float
    reward: float
    utility: float

    @property
    def level_completed(self) -> bool:
        return bool(self.eliminated_pigs) and self.remaining_pigs == 0

    @property
    def productive(self) -> bool:
        return self.reward > 0


def trace_flight(
    projectile: Projectile,
    scene: CollisionScene,
    duration: float,
    ground_y: float,
) -> FlightTermination:
    if not isfinite(duration) or duration < 0:
        raise ValueError("Invalid flight duration")

    if not isfinite(ground_y):
        raise ValueError("Invalid ground position")

    floor = ground_y + scene.radius

    if projectile.origin.y <= floor:
        return FlightTermination(0.0, None, True)

    landing = Trajectory(projectile).landing_time(floor)

    grounded = landing is not None and landing <= duration

    limit = landing if grounded else duration

    collision = scene.first_collision(
        projectile,
        limit,
    )

    if collision is not None:
        return FlightTermination(
            collision.time,
            collision,
            False,
        )

    return FlightTermination(
        limit,
        None,
        grounded,
    )


def evaluate_ability(
    prediction: AbilityPrediction,
    graph: SupportGraph,
    coordinates: SlingshotCoordinates,
    *,
    ground_y: float,
    projectile_mass: float,
    radius: float = 0.0,
    duration: float = 5.0,
    config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
    full_split_mass: bool = False,
    breach=None,
    terrain=(),
) -> AbilityEvaluation:
    if not isfinite(projectile_mass) or projectile_mass <= 0:
        raise ValueError("Invalid projectile mass")

    if not isfinite(radius) or radius < 0:
        raise ValueError("Invalid projectile radius")

    if not isfinite(duration) or duration <= 0:
        raise ValueError("Invalid duration")

    if not isfinite(ground_y):
        raise ValueError("Invalid ground position")

    if coordinates.scale != 1.0:
        raise ValueError("Evaluation requires pixel-scale coordinates")

    activation = prediction.activation_time

    if activation is not None and activation > duration:
        raise ValueError("Activation exceeds flight duration")

    boxes = tuple(
        to_collision_box(
            str(identifier),
            entity.bbox,
            coordinates,
        )
        for identifier, entity in sorted(graph.entities.items())
    )

    relative_ground = coordinates.to_relative(
        Point(coordinates.origin.x, ground_y),
    ).y

    obstacles = (*boxes, *terrain)
    scene = CollisionScene(obstacles, radius)

    impacts: list[FlightImpact] = []
    effects: list[AreaEffect] = []

    activation_reached = False
    blocked = False

    first_duration = duration if activation is None else activation

    initial = trace_flight(
        prediction.initial,
        scene,
        first_duration,
        relative_ground,
    )

    flight_time = initial.time

    if initial.collision is not None:
        impacts.append(
            FlightImpact(
                branch="initial",
                collision=initial.collision,
                time=initial.time,
                mass=projectile_mass,
            )
        )

    if activation is not None:
        blocked = initial.collision is not None or initial.grounded

        if not blocked:
            activation_reached = True

            effects.extend(prediction.effects)

            branch_count = len(prediction.branches)

            if branch_count:
                divisor = 1 if full_split_mass else branch_count

                branch_mass = projectile_mass / divisor

                branch_radius = radius / sqrt(divisor)

                branch_scene = CollisionScene(
                    obstacles,
                    branch_radius,
                )

                for branch in prediction.branches:
                    remaining = duration - branch.start_time

                    if remaining < 0:
                        continue

                    termination = trace_flight(
                        branch.projectile,
                        branch_scene,
                        remaining,
                        relative_ground,
                    )

                    absolute_time = branch.start_time + termination.time

                    flight_time = max(
                        flight_time,
                        absolute_time,
                    )

                    collision = termination.collision

                    if collision is None:
                        continue

                    impacts.append(
                        FlightImpact(
                            branch=branch.label,
                            collision=collision,
                            time=absolute_time,
                            mass=branch_mass,
                        )
                    )

                    contact = prediction.contact_effect

                    if contact is not None:
                        effect = contact.at_contact(
                            collision.position,
                            absolute_time,
                        )

                        if effect is not None:
                            effects.append(effect)

    impacts.sort(
        key=lambda impact: (
            impact.time,
            impact.branch,
        )
    )

    eliminated: set[int] = set()
    destroyed: set[int] = set()
    fallen_pigs: set[int] = set()
    fallen_blocks: set[int] = set()
    delivered: dict[int, float] = {}

    for impact in impacts:
        target = impact.target_id

        if target in eliminated or target in destroyed:
            continue

        if target < 0 or target in graph.indestructible:
            continue

        mass = impact.mass

        if full_split_mass:
            mass += delivered.get(target, 0.0)
            delivered[target] = mass

        result = simulate_destruction(
            graph=graph,
            target_id=target,
            projectile_mass=mass,
            impact_speed=impact.speed,
            ground_y=ground_y,
            gravity=prediction.initial.gravity,
        )

        eliminated.update(result.eliminated_pigs)
        destroyed.update(result.destroyed_blocks)
        fallen_pigs.update(result.fallen_pigs)
        fallen_blocks.update(result.fallen_blocks)

    fallen_pigs.difference_update(eliminated)
    fallen_blocks.difference_update(destroyed)

    influences: dict[int, float] = {}

    for effect in effects:
        for box in boxes:
            identifier = int(box.identifier)

            if identifier in graph.indestructible:
                continue

            nearest = Point(
                max(
                    box.minimum.x,
                    min(effect.center.x, box.maximum.x),
                ),
                max(
                    box.minimum.y,
                    min(effect.center.y, box.maximum.y),
                ),
            )

            influence = effect.influence_at(nearest)

            if influence > 0:
                influences[identifier] = max(
                    influences.get(identifier, 0.0),
                    influence,
                )

    pig_ids = {
        identifier
        for identifier, entity in graph.entities.items()
        if isinstance(entity, Pig)
    }

    remaining_pigs = len(pig_ids - eliminated)

    reward = (
        config.pig_reward * len(eliminated)
        + config.block_reward * len(destroyed)
        + config.fallen_pig_reward * len(fallen_pigs)
        + config.fallen_block_reward * len(fallen_blocks)
    )

    utility = reward - (config.flight_time_penalty * flight_time)

    if breach is not None and reward > 0 and not eliminated:
        flights = (
            [branch.projectile for branch in prediction.branches]
            if activation_reached and prediction.branches
            else [prediction.initial]
        )
        utility += breach_bonus(min(breach.cost(flight) for flight in flights))

    if pig_ids and remaining_pigs == 0:
        utility += config.completion_bonus

    return AbilityEvaluation(
        prediction=prediction,
        activation_reached=activation_reached,
        blocked_before_activation=blocked,
        impacts=tuple(impacts),
        effects=tuple(effects),
        area_influence=tuple(sorted(influences.items())),
        eliminated_pigs=frozenset(eliminated),
        destroyed_blocks=frozenset(destroyed),
        fallen_pigs=frozenset(fallen_pigs),
        fallen_blocks=frozenset(fallen_blocks),
        remaining_pigs=remaining_pigs,
        flight_time=flight_time,
        reward=reward,
        utility=utility,
    )
