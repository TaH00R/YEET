from dataclasses import replace
from math import isfinite

from yeet.control.ability_activation import (
    create_activation_intent,
)
from yeet.control.ability_effects import SPLIT_OBSERVATION_WINDOW
from yeet.physics.area_damage import AreaDamageConfig
from yeet.physics.damage import DamageConfig
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_planner import (
    AbilityLaunch,
    candidate_projectile,
)
from yeet.planning.ability_search import (
    AbilitySearchConfig,
    search_activation,
)
from yeet.planning.adaptive import AdaptiveShotContext
from yeet.planning.evaluation import DEFAULT_EVALUATION_CONFIG
from yeet.planning.exploration import already_attempted
from yeet.planning.split_search import propose_split_launches
from yeet.world.abilities import (
    BirdAbility,
    BirdSpecies,
    initial_ability_state,
)

EARLIEST_CONFIRMED_ACTIVATION = 0.35
LATEST_RELIABLE_SPLIT = 1.5
DASH_COLLISION_MARGIN = 0.25
MINIMUM_DASH_GAIN = 100.0


def plan_selected_activation(
    planner,
    state,
    ordinary,
    selected,
    *,
    profile_verified=False,
):
    bird = state.loaded_bird

    if (
        bird is None
        or (bird.species, bird.ability.ability)
        not in {
            (BirdSpecies.CHUCK, BirdAbility.ACCELERATE),
            (BirdSpecies.BLUES, BirdAbility.SPLIT),
        }
        or not profile_verified
        or not ordinary.productive
        or selected.reward <= 0
    ):
        return None, None

    bird = replace(
        bird,
        ability_state=initial_ability_state(bird.ability),
    )

    candidate = selected.candidate

    projectile = candidate_projectile(
        candidate,
        planner.launch_model,
        planner.position_model,
        planner.gravity,
    )

    graph = build_support_graph(
        ordinary.considered_blocks,
        state.pigs,
        ground_y=ordinary.ground_y,
    )

    search = search_activation(
        projectile,
        bird.ability.ability,
        graph,
        ordinary.coordinates,
        ground_y=ordinary.ground_y,
        projectile_mass=candidate.projectile_mass,
        radius=ordinary.radius,
        breach=ordinary.breach,
        terrain=ordinary.terrain,
        config=AbilitySearchConfig(
            minimum_activation=EARLIEST_CONFIRMED_ACTIVATION,
            collision_margin=DASH_COLLISION_MARGIN,
        ),
    )

    if (
        not search.uses_ability
        or search.baseline.evaluation.reward <= 0
        or not worthwhile_dash(search, selected)
    ):
        return None, None

    launch = AbilityLaunch(
        candidate=candidate,
        projectile=projectile,
        search=search,
    )

    intent = create_activation_intent(
        f"{state.frame_id}:{candidate.candidate_id}",
        bird,
        launch,
        profile_verified=profile_verified,
    )

    if intent is None:
        return None, None

    return launch, intent


def displaced_gain(search, ordinary_utility):
    return min(search.gain, search.best.score - ordinary_utility)


def worthwhile_dash(search, selected, minimum_gain=MINIMUM_DASH_GAIN):
    """A dash changes the whole path, so a shorter flight alone is no reason."""
    return displaced_gain(
        search, selected.utility
    ) >= minimum_gain and justifies_replacement(search, selected)


def pig_shots_first(evaluations, pigs):
    identifiers = {pig.id for pig in pigs}

    return sorted(
        evaluations,
        key=lambda evaluation: evaluation.candidate.target_id not in identifiers,
    )


def justifies_replacement(
    search,
    selected,
    config=DEFAULT_EVALUATION_CONFIG,
):
    if selected.reward < config.pig_reward:
        return True

    return search.best.score - selected.utility >= config.pig_reward


def expected_ability_utility(
    ordinary_utility,
    activation_gain,
    *,
    activation_probability=0.5,
):
    if not all(
        isfinite(value)
        for value in (
            ordinary_utility,
            activation_gain,
            activation_probability,
        )
    ):
        raise ValueError("Non-finite ability utility")

    if not 0 <= activation_probability <= 1:
        raise ValueError("Invalid activation probability")

    return ordinary_utility + activation_probability * activation_gain


def split_evaluations(planner, state, ordinary, config):
    proposals = propose_split_launches(
        planner,
        state.pigs,
        ordinary.coordinates,
        ordinary.radius,
        minimum_activation=config.minimum_activation,
        maximum_activation=config.maximum_activation,
    )

    context = AdaptiveShotContext(state, ordinary, planner)

    first_id = 1 + max(
        (
            evaluation.candidate.candidate_id
            for evaluation in ordinary.planning.ranking.evaluations
        ),
        default=-1,
    )

    evaluations = (
        context.evaluate(parameters, first_id + index)
        for index, parameters in enumerate(proposals)
    )

    return [evaluation for evaluation in evaluations if evaluation is not None]


def select_ability_strategy(
    planner,
    state,
    ordinary,
    selected,
    *,
    profile_verified=False,
    allow_alternative=True,
    excluded=(),
):
    bird = state.loaded_bird

    if bird is None:
        return selected, None, None

    if bird.species == BirdSpecies.CHUCK:
        launch, intent = plan_selected_activation(
            planner,
            state,
            ordinary,
            selected,
            profile_verified=profile_verified,
        )

        return selected, launch, intent

    if (
        not profile_verified
        or not ordinary.productive
        or selected.reward <= 0
        or (bird.species, bird.ability.ability)
        not in {
            (BirdSpecies.BLUES, BirdAbility.SPLIT),
            (BirdSpecies.BOMB, BirdAbility.EXPLODE),
            (BirdSpecies.MATILDA, BirdAbility.EGG_DROP),
            (BirdSpecies.HAL, BirdAbility.BOOMERANG),
            (BirdSpecies.BUBBLES, BirdAbility.INFLATE),
            (BirdSpecies.STELLA, BirdAbility.BUBBLE_LIFT),
        }
    ):
        return selected, None, None

    bird = replace(
        bird,
        ability_state=initial_ability_state(bird.ability),
    )

    graph = build_support_graph(
        ordinary.considered_blocks,
        state.pigs,
        ground_y=ordinary.ground_y,
    )

    reference_energy = DamageConfig().reference_break_energy

    area_config = None

    if bird.ability.ability in {
        BirdAbility.EXPLODE,
        BirdAbility.SHOCKWAVE,
        BirdAbility.EGG_DROP,
    }:
        area_config = AreaDamageConfig(
            explosion_budget=reference_energy * 4,
            shockwave_budget=reference_energy * 2,
            egg_drop_budget=reference_energy * 2,
        )

    config = AbilitySearchConfig(
        minimum_activation=EARLIEST_CONFIRMED_ACTIVATION,
        collision_margin=(
            SPLIT_OBSERVATION_WINDOW
            if bird.ability.ability is BirdAbility.SPLIT
            else 0.10
        ),
        area_damage_config=area_config,
        full_split_mass=bird.ability.ability is BirdAbility.SPLIT,
        maximum_activation=(
            LATEST_RELIABLE_SPLIT if bird.ability.ability is BirdAbility.SPLIT else None
        ),
    )

    evaluations = [selected]

    if allow_alternative:
        evaluations.extend(
            pig_shots_first(
                ordinary.planning.ranking.evaluations,
                state.pigs,
            )
        )

        if bird.ability.ability is BirdAbility.SPLIT:
            evaluations[1:1] = split_evaluations(planner, state, ordinary, config)

    seen = set()

    best_evaluation = selected
    best_launch = None
    best_intent = None
    best_score = selected.utility

    for evaluation in evaluations:
        candidate = evaluation.candidate

        key = (
            round(candidate.pullback_distance, 8),
            round(candidate.pullback_angle, 8),
            candidate.projectile_mass,
        )

        if key in seen or (
            evaluation is not selected
            and already_attempted(
                candidate.pullback_distance,
                candidate.pullback_angle,
                excluded,
                distance_tolerance=1.0,
                angle_tolerance=1.0,
            )
        ):
            continue

        if len(seen) >= 24:
            break

        seen.add(key)

        projectile = candidate_projectile(
            candidate,
            planner.launch_model,
            planner.position_model,
            planner.gravity,
        )

        search = search_activation(
            projectile,
            bird.ability.ability,
            graph,
            ordinary.coordinates,
            ground_y=ordinary.ground_y,
            projectile_mass=candidate.projectile_mass,
            radius=ordinary.radius,
            breach=ordinary.breach,
            terrain=ordinary.terrain,
            config=config,
        )

        if (
            not search.uses_ability
            or search.gain <= 0
            or not search.best.productive
            or search.activation_time is None
            or search.activation_time < config.minimum_activation
        ):
            continue

        if not justifies_replacement(search, selected):
            continue

        adjusted_score = expected_ability_utility(
            evaluation.utility,
            displaced_gain(search, evaluation.utility),
        )

        print(
            "Ability candidate: "
            f"id={candidate.candidate_id} "
            f"ordinary={evaluation.utility:.2f} "
            f"baseline={search.baseline.score:.2f} "
            f"activated={search.best.score:.2f} "
            f"gain={search.gain:.2f} "
            f"expected={adjusted_score:.2f} "
            f"required={best_score:.2f}"
        )

        if adjusted_score <= best_score:
            continue

        launch = AbilityLaunch(
            candidate=candidate,
            projectile=projectile,
            search=search,
        )

        intent = create_activation_intent(
            f"{state.frame_id}:{candidate.candidate_id}",
            bird,
            launch,
            profile_verified=profile_verified,
        )

        if intent is None:
            continue

        best_evaluation = evaluation
        best_launch = launch
        best_intent = intent
        best_score = adjusted_score

    print(
        "Ability selection: "
        f"ordinary={selected.utility:.2f} "
        f"expected={best_score:.2f} "
        f"searched={len(seen)} "
        f"activated={best_intent is not None}"
    )

    return best_evaluation, best_launch, best_intent
