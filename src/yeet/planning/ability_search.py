from dataclasses import dataclass
from math import isfinite

from yeet.physics.ability_prediction import (
    AbilityPredictionConfig,
)
from yeet.physics.area_damage import (
    AreaDamageConfig,
    AreaDamageResult,
    estimate_area_damage,
)
from yeet.physics.projectile import Projectile
from yeet.physics.special_ability_prediction import predict_extended_ability
from yeet.physics.support_graph import SupportGraph
from yeet.planning.ability_evaluation import (
    AbilityEvaluation,
    evaluate_ability,
)
from yeet.planning.evaluation import (
    DEFAULT_EVALUATION_CONFIG,
    EvaluationConfig,
)
from yeet.world.abilities import BirdAbility
from yeet.world.geometry import SlingshotCoordinates

SUPPORTED_ABILITIES = frozenset(
    {
        BirdAbility.ACCELERATE,
        BirdAbility.SPLIT,
        BirdAbility.EXPLODE,
        BirdAbility.SHOCKWAVE,
        BirdAbility.EGG_DROP,
        BirdAbility.BOOMERANG,
        BirdAbility.INFLATE,
        BirdAbility.BUBBLE_LIFT,
    }
)


@dataclass(frozen=True, slots=True)
class AbilitySearchConfig:
    duration: float = 5.0
    minimum_activation: float = 0.10
    collision_margin: float = 0.03
    coarse_samples: int = 16
    refinement_samples: int = 9
    refinement_rounds: int = 2
    area_weight: float = 0.0
    minimum_gain: float = 1e-6
    area_damage_config: AreaDamageConfig | None = None
    full_split_mass: bool = False
    maximum_activation: float | None = None

    def __post_init__(self):
        if not isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Invalid duration")

        for value in (
            self.minimum_activation,
            self.collision_margin,
            self.area_weight,
            self.minimum_gain,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid search parameter")

        if self.area_damage_config is not None and self.area_weight:
            raise ValueError("Cannot combine area scoring modes")

        if self.maximum_activation is not None and not (
            self.minimum_activation < self.maximum_activation <= self.duration
        ):
            raise ValueError("Invalid maximum activation")

        if self.minimum_activation >= self.duration:
            raise ValueError("Invalid minimum activation")

        for value in (
            self.coarse_samples,
            self.refinement_samples,
        ):
            if type(value) is not int or not 2 <= value <= 128:
                raise ValueError("Invalid sample count")

        if (
            type(self.refinement_rounds) is not int
            or not 0 <= self.refinement_rounds <= 5
        ):
            raise ValueError("Invalid refinement rounds")


@dataclass(frozen=True, slots=True)
class AbilitySearchCandidate:
    evaluation: AbilityEvaluation
    area_score: float
    score: float
    area_damage: AreaDamageResult | None = None

    @property
    def activation_time(self) -> float | None:
        return self.evaluation.prediction.activation_time

    @property
    def activated(self) -> bool:
        return self.evaluation.activation_reached

    @property
    def productive(self) -> bool:
        return self.evaluation.reward > 0 or self.area_score > 0


@dataclass(frozen=True, slots=True)
class AbilitySearchResult:
    ability: BirdAbility
    baseline: AbilitySearchCandidate
    best: AbilitySearchCandidate
    candidates: tuple[AbilitySearchCandidate, ...]
    attempted: int
    rejected: int

    @property
    def uses_ability(self) -> bool:
        return self.best.activated

    @property
    def activation_time(self) -> float | None:
        return self.best.activation_time

    @property
    def gain(self) -> float:
        return self.best.score - self.baseline.score

    @property
    def evaluated(self) -> int:
        return len(self.candidates)


def score_evaluation(
    evaluation: AbilityEvaluation,
    area_weight: float = 0.0,
) -> AbilitySearchCandidate:
    if not isfinite(area_weight) or area_weight < 0:
        raise ValueError("Invalid area weight")

    removed = (
        evaluation.destroyed_blocks
        | evaluation.eliminated_pigs
        | evaluation.fallen_blocks
        | evaluation.fallen_pigs
    )

    influence = sum(
        value
        for identifier, value in evaluation.area_influence
        if identifier not in removed
    )

    area_score = area_weight * influence

    return AbilitySearchCandidate(
        evaluation=evaluation,
        area_score=area_score,
        score=evaluation.utility + area_score,
    )


def evenly_spaced(
    lower: float,
    upper: float,
    count: int,
) -> tuple[float, ...]:
    if upper < lower:
        return ()

    if upper == lower:
        return (lower,)

    step = upper / (count - 1) - lower / (count - 1)

    return (
        lower,
        *(lower + step * index for index in range(1, count - 1)),
        upper,
    )


def candidate_key(
    candidate: AbilitySearchCandidate,
) -> tuple[float, bool, float]:
    time = candidate.activation_time

    return (
        candidate.score,
        not candidate.activated,
        -(time if time is not None else 0.0),
    )


def search_activation(
    projectile: Projectile,
    ability: BirdAbility,
    graph: SupportGraph,
    coordinates: SlingshotCoordinates,
    *,
    ground_y: float,
    projectile_mass: float,
    radius: float = 0.0,
    config: AbilitySearchConfig | None = None,
    prediction_config: AbilityPredictionConfig | None = None,
    evaluation_config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
    breach=None,
    terrain=(),
) -> AbilitySearchResult:
    config = config or AbilitySearchConfig()

    def evaluate(
        activation: float | None,
    ) -> AbilitySearchCandidate:
        prediction = predict_extended_ability(
            projectile,
            ability,
            activation,
            config=prediction_config,
        )

        evaluation = evaluate_ability(
            prediction,
            graph,
            coordinates,
            ground_y=ground_y,
            projectile_mass=projectile_mass,
            radius=radius,
            duration=config.duration,
            config=evaluation_config,
            full_split_mass=config.full_split_mass,
            breach=breach,
            terrain=terrain,
        )

        if config.area_damage_config is None:
            return score_evaluation(
                evaluation,
                config.area_weight,
            )

        excluded = (
            evaluation.destroyed_blocks
            | evaluation.eliminated_pigs
            | evaluation.fallen_blocks
            | evaluation.fallen_pigs
        )

        damage = estimate_area_damage(
            graph,
            ability,
            evaluation.area_influence,
            config.area_damage_config,
            excluded=excluded,
        )

        area_score = (
            damage.estimated_pig_credit * evaluation_config.pig_reward
            + damage.estimated_block_credit * evaluation_config.block_reward
        )

        return AbilitySearchCandidate(
            evaluation=evaluation,
            area_score=area_score,
            score=evaluation.utility + area_score,
            area_damage=damage,
        )

    baseline = evaluate(None)

    candidates = [baseline]
    attempted = 1
    rejected = 0

    lower = config.minimum_activation

    upper = (
        min(
            config.duration,
            baseline.evaluation.flight_time,
        )
        - config.collision_margin
    )

    if config.maximum_activation is not None:
        upper = min(upper, config.maximum_activation)

    if ability not in SUPPORTED_ABILITIES or upper < lower:
        return AbilitySearchResult(
            ability=ability,
            baseline=baseline,
            best=baseline,
            candidates=(baseline,),
            attempted=attempted,
            rejected=rejected,
        )

    seen: set[float] = set()

    def consider(time: float):
        nonlocal attempted, rejected

        key = round(time, 10)

        if key in seen:
            return

        seen.add(key)
        attempted += 1

        candidate = evaluate(time)

        if not candidate.activated:
            rejected += 1
            return

        candidates.append(candidate)

    grid = evenly_spaced(
        lower,
        upper,
        config.coarse_samples,
    )

    for time in grid:
        consider(time)

    step = (upper - lower) / (config.coarse_samples - 1)

    for _ in range(config.refinement_rounds):
        active = [candidate for candidate in candidates if candidate.activated]

        if not active or step <= 0:
            break

        best_active = max(
            active,
            key=candidate_key,
        )

        center = best_active.activation_time

        if center is None:
            break

        left = max(lower, center - step)
        right = min(upper, center + step)

        for time in evenly_spaced(
            left,
            right,
            config.refinement_samples,
        ):
            consider(time)

        step = (right - left) / (config.refinement_samples - 1)

    eligible = [
        candidate
        for candidate in candidates
        if (
            candidate.activated
            and candidate.productive
            and candidate.score > baseline.score + config.minimum_gain
        )
    ]

    best = max(eligible, key=candidate_key) if eligible else baseline

    ranked = tuple(
        sorted(
            candidates,
            key=candidate_key,
            reverse=True,
        )
    )

    return AbilitySearchResult(
        ability=ability,
        baseline=baseline,
        best=best,
        candidates=ranked,
        attempted=attempted,
        rejected=rejected,
    )
