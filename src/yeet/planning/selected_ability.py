from dataclasses import replace

from yeet.control.ability_activation import (
    create_activation_intent,
)
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_planner import (
    AbilityLaunch,
    candidate_projectile,
)
from yeet.planning.ability_search import search_activation
from yeet.world.abilities import (
    BirdAbility,
    BirdSpecies,
    initial_ability_state,
)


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
        or bird.species != BirdSpecies.CHUCK
        or bird.ability.ability != BirdAbility.ACCELERATE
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
        BirdAbility.ACCELERATE,
        graph,
        ordinary.coordinates,
        ground_y=ordinary.ground_y,
        projectile_mass=candidate.projectile_mass,
        radius=ordinary.radius,
    )

    if not search.uses_ability or search.baseline.evaluation.reward <= 0:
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
