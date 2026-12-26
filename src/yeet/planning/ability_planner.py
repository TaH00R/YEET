from dataclasses import dataclass, replace
from math import cos, isfinite, radians, sin

from yeet.physics.ability_prediction import AbilityPredictionConfig
from yeet.physics.launch_model import LaunchModel
from yeet.physics.projectile import Projectile
from yeet.physics.projectile_mass import (
    ProjectileMassConfig,
    estimate_projectile_mass,
)
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.physics.support_graph import (
    SupportGraph,
    build_support_graph,
)
from yeet.planning.ability_search import (
    SUPPORTED_ABILITIES,
    AbilitySearchCandidate,
    AbilitySearchConfig,
    AbilitySearchResult,
    search_activation,
)
from yeet.planning.candidate import ShotCandidate
from yeet.planning.evaluation import (
    DEFAULT_EVALUATION_CONFIG,
    EvaluationConfig,
)
from yeet.planning.ranking import RankingResult
from yeet.planning.world_planner import (
    WorldPlanner,
    WorldPlanningResult,
)
from yeet.world.abilities import (
    AbilityState,
    ActivationMode,
    BirdAbility,
)
from yeet.world.geometry import Point, SlingshotCoordinates
from yeet.world.state import WorldState


@dataclass(frozen=True, slots=True)
class AbilityLaunch:
    candidate: ShotCandidate
    projectile: Projectile
    search: AbilitySearchResult

    @property
    def best(self) -> AbilitySearchCandidate:
        return self.search.best

    @property
    def activation_time(self) -> float | None:
        return self.search.activation_time

    @property
    def score(self) -> float:
        return self.best.score


@dataclass(frozen=True, slots=True)
class AbilityPlanningResult:
    launches: tuple[AbilityLaunch, ...]
    available_launches: int

    @property
    def best(self) -> AbilityLaunch | None:
        return self.launches[0] if self.launches else None

    @property
    def best_ordinary(self) -> AbilityLaunch | None:
        return max(
            self.launches,
            key=lambda launch: (
                launch.search.baseline.score,
                -launch.candidate.candidate_id,
            ),
            default=None,
        )

    @property
    def uses_ability(self) -> bool:
        return self.best is not None and self.best.search.uses_ability

    @property
    def evaluated_launches(self) -> int:
        return len(self.launches)

    @property
    def evaluated_predictions(self) -> int:
        return sum(launch.search.evaluated for launch in self.launches)

    @property
    def attempted_predictions(self) -> int:
        return sum(launch.search.attempted for launch in self.launches)

    @property
    def gain(self) -> float:
        best = self.best
        ordinary = self.best_ordinary

        if best is None or ordinary is None:
            return 0.0

        return best.score - ordinary.search.baseline.score


@dataclass(frozen=True, slots=True)
class AbilityWorldPlanningResult:
    ordinary: WorldPlanningResult
    abilities: AbilityPlanningResult
    ability: BirdAbility
    activation_allowed: bool


def candidate_projectile(
    candidate: ShotCandidate,
    launch_model: LaunchModel,
    position_model: LaunchPositionModel,
    gravity: float,
) -> Projectile:
    theta = radians(candidate.pullback_angle)

    pullback = Point(
        candidate.pullback_distance * cos(theta),
        candidate.pullback_distance * sin(theta),
    )

    return Projectile(
        position_model.predict(pullback),
        launch_model.predict(pullback),
        gravity,
    )


def rank_ability_launches(
    ranking: RankingResult,
    graph: SupportGraph,
    coordinates: SlingshotCoordinates,
    launch_model: LaunchModel,
    position_model: LaunchPositionModel,
    ability: BirdAbility,
    *,
    gravity: float,
    ground_y: float,
    radius: float = 0.0,
    max_launches: int = 8,
    config: AbilitySearchConfig | None = None,
    prediction_config: AbilityPredictionConfig | None = None,
    evaluation_config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
) -> AbilityPlanningResult:
    if type(max_launches) is not int or not 1 <= max_launches <= 64:
        raise ValueError("Invalid launch budget")

    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Invalid gravity")

    if not isfinite(ground_y):
        raise ValueError("Invalid ground position")

    if not isfinite(radius) or radius < 0:
        raise ValueError("Invalid projectile radius")

    seen: set[tuple[float, float, float]] = set()
    launches: list[AbilityLaunch] = []

    for evaluation in ranking.evaluations:
        candidate = evaluation.candidate

        key = (
            round(candidate.pullback_distance, 8),
            round(candidate.pullback_angle, 8),
            candidate.projectile_mass,
        )

        if key in seen:
            continue

        seen.add(key)

        projectile = candidate_projectile(
            candidate,
            launch_model,
            position_model,
            gravity,
        )

        result = search_activation(
            projectile,
            ability,
            graph,
            coordinates,
            ground_y=ground_y,
            projectile_mass=candidate.projectile_mass,
            radius=radius,
            config=config,
            prediction_config=prediction_config,
            evaluation_config=evaluation_config,
        )

        launches.append(
            AbilityLaunch(
                candidate=candidate,
                projectile=projectile,
                search=result,
            )
        )

        if len(launches) >= max_launches:
            break

    launches.sort(
        key=lambda launch: (
            -launch.score,
            launch.search.uses_ability,
            -launch.best.evaluation.reward,
            launch.candidate.candidate_id,
        )
    )

    return AbilityPlanningResult(
        launches=tuple(launches),
        available_launches=len(ranking.evaluations),
    )


def plan_world_abilities(
    planner: WorldPlanner,
    state: WorldState,
    *,
    ground_y: float,
    max_launches: int = 8,
    config: AbilitySearchConfig | None = None,
    prediction_config: AbilityPredictionConfig | None = None,
    mass_config: ProjectileMassConfig | None = None,
) -> AbilityWorldPlanningResult:
    bird = state.loaded_bird

    if bird is None:
        raise ValueError("Missing loaded bird")

    observed_radius = (
        min(
            bird.bbox.width,
            bird.bbox.height,
        )
        / 2
    )

    radius = max(
        planner.config.min_radius,
        min(
            planner.config.max_radius,
            observed_radius,
        ),
    )

    effective_mass_config = mass_config or ProjectileMassConfig(
        reference_mass=planner.config.projectile_mass,
    )

    projectile_mass = estimate_projectile_mass(
        bird.species,
        radius,
        effective_mass_config,
    )

    shadow_planner = WorldPlanner(
        planner.launch_model,
        planner.position_model,
        planner.gravity,
        domain=planner.domain,
        config=replace(
            planner.config,
            projectile_mass=projectile_mass,
            scale_projectile_mass=False,
        ),
    )

    ordinary = shadow_planner.plan(
        state,
        ground_y=ground_y,
    )

    activation_allowed = (
        bird.ability_state == AbilityState.READY
        and bird.ability.activation == ActivationMode.TAP
        and bird.ability.ability in SUPPORTED_ABILITIES
    )

    ability = bird.ability.ability if activation_allowed else BirdAbility.NONE

    graph = build_support_graph(
        ordinary.considered_blocks,
        state.pigs,
        ground_y=ordinary.ground_y,
    )

    result = rank_ability_launches(
        ordinary.planning.ranking,
        graph,
        ordinary.coordinates,
        planner.launch_model,
        planner.position_model,
        ability,
        gravity=planner.gravity,
        ground_y=ordinary.ground_y,
        radius=ordinary.radius,
        max_launches=max_launches,
        config=config,
        prediction_config=prediction_config,
    )

    return AbilityWorldPlanningResult(
        ordinary=ordinary,
        abilities=result,
        ability=ability,
        activation_allowed=activation_allowed,
    )
