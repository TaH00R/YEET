from dataclasses import dataclass
from math import cos, hypot, radians, sin

from yeet.physics.ability_prediction import AbilityPredictionConfig
from yeet.physics.launch_model import LaunchModel
from yeet.physics.projectile import Projectile
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotDomain,
)
from yeet.physics.support_graph import SupportGraph
from yeet.planning.ability_planner import (
    AbilityLaunch,
    AbilityPlanningResult,
)
from yeet.planning.ability_search import (
    SUPPORTED_ABILITIES,
    AbilitySearchConfig,
    evenly_spaced,
    search_activation,
)
from yeet.planning.candidate import ShotCandidate
from yeet.planning.evaluation import (
    DEFAULT_EVALUATION_CONFIG,
    EvaluationConfig,
)
from yeet.planning.ranking import RankingResult
from yeet.world.abilities import BirdAbility
from yeet.world.geometry import Point, SlingshotCoordinates


@dataclass(frozen=True, slots=True)
class AbilityExplorationConfig:
    distance_samples: int = 3
    angle_samples: int = 5

    def __post_init__(self):
        for value in (
            self.distance_samples,
            self.angle_samples,
        ):
            if type(value) is not int or not 2 <= value <= 16:
                raise ValueError("Invalid grid sample count")

        if self.distance_samples * self.angle_samples > 64:
            raise ValueError("Exploration budget exceeded")


@dataclass(frozen=True, slots=True)
class AbilityExplorationResult:
    shortlist: AbilityPlanningResult
    combined: AbilityPlanningResult
    explored: tuple[AbilityLaunch, ...]
    duplicates: int

    @property
    def best(self) -> AbilityLaunch | None:
        return self.combined.best

    @property
    def best_source(self) -> str | None:
        if self.best is None:
            return None

        if self.best in self.explored:
            return "exploration"

        return "shortlist"

    @property
    def ability_exclusive(self) -> bool:
        best = self.best

        return (
            best is not None
            and best.search.uses_ability
            and not best.search.baseline.productive
            and best.best.productive
        )

    @property
    def gain_over_shortlist(self) -> float | None:
        best = self.best
        previous = self.shortlist.best

        if best is None or previous is None:
            return None

        return best.score - previous.score

    @property
    def attempted_predictions(self) -> int:
        return sum(launch.search.attempted for launch in self.explored)


def generate_launch_grid(
    domain: ShotDomain,
    config: AbilityExplorationConfig,
) -> tuple[tuple[float, float], ...]:
    distances = evenly_spaced(
        domain.minimum_distance,
        domain.maximum_distance,
        config.distance_samples,
    )

    angles = evenly_spaced(
        domain.minimum_angle,
        domain.maximum_angle,
        config.angle_samples,
    )

    return tuple((distance, angle) for distance in distances for angle in angles)


def expand_ability_launches(
    shortlist: AbilityPlanningResult,
    original_ranking: RankingResult,
    graph: SupportGraph,
    coordinates: SlingshotCoordinates,
    launch_model: LaunchModel,
    position_model: LaunchPositionModel,
    ability: BirdAbility,
    *,
    gravity: float,
    ground_y: float,
    projectile_mass: float,
    radius: float = 0.0,
    domain: ShotDomain | None = None,
    config: AbilitySearchConfig | None = None,
    exploration_config: AbilityExplorationConfig | None = None,
    prediction_config: AbilityPredictionConfig | None = None,
    evaluation_config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
) -> AbilityExplorationResult:
    if ability not in SUPPORTED_ABILITIES:
        return AbilityExplorationResult(
            shortlist=shortlist,
            combined=shortlist,
            explored=(),
            duplicates=0,
        )

    domain = domain or ShotDomain()

    exploration_config = exploration_config or AbilityExplorationConfig()

    original_candidates = [
        evaluation.candidate for evaluation in original_ranking.evaluations
    ]

    existing_candidates = [launch.candidate for launch in shortlist.launches]

    known = original_candidates + existing_candidates

    seen = {
        (
            round(candidate.pullback_distance, 8),
            round(candidate.pullback_angle, 8),
            candidate.projectile_mass,
        )
        for candidate in known
    }

    next_id = 1 + max(
        (candidate.candidate_id for candidate in known),
        default=-1,
    )

    explored: list[AbilityLaunch] = []
    duplicates = 0

    for distance, angle in generate_launch_grid(
        domain,
        exploration_config,
    ):
        key = (
            round(distance, 8),
            round(angle, 8),
            projectile_mass,
        )

        if key in seen:
            duplicates += 1
            continue

        seen.add(key)

        theta = radians(angle)

        pullback = Point(
            distance * cos(theta),
            distance * sin(theta),
        )

        projectile = Projectile(
            position_model.predict(pullback),
            launch_model.predict(pullback),
            gravity,
        )

        if projectile.velocity.x <= 0:
            continue

        result = search_activation(
            projectile,
            ability,
            graph,
            coordinates,
            ground_y=ground_y,
            projectile_mass=projectile_mass,
            radius=radius,
            config=config,
            prediction_config=prediction_config,
            evaluation_config=evaluation_config,
        )

        baseline = result.baseline.evaluation

        if baseline.impacts:
            impact = baseline.impacts[0]

            target_id = impact.target_id
            impact_speed = impact.speed
        else:
            target_id = None

            velocity = projectile.velocity_at(
                baseline.flight_time,
            )

            impact_speed = hypot(
                velocity.x,
                velocity.y,
            )

        candidate = ShotCandidate(
            candidate_id=next_id,
            pullback_distance=distance,
            pullback_angle=angle,
            projectile_mass=projectile_mass,
            impact_speed=impact_speed,
            flight_time=baseline.flight_time,
            target_id=target_id,
        )

        next_id += 1

        explored.append(
            AbilityLaunch(
                candidate=candidate,
                projectile=projectile,
                search=result,
            )
        )

    combined = sorted(
        (*shortlist.launches, *explored),
        key=lambda launch: (
            -launch.score,
            launch.search.uses_ability,
            -launch.best.evaluation.reward,
            launch.candidate.candidate_id,
        ),
    )

    return AbilityExplorationResult(
        shortlist=shortlist,
        combined=AbilityPlanningResult(
            launches=tuple(combined),
            available_launches=(shortlist.available_launches + len(explored)),
        ),
        explored=tuple(explored),
        duplicates=duplicates,
    )
