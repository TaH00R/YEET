from dataclasses import dataclass

from yeet.physics.ability_prediction import AbilityPredictionConfig
from yeet.physics.projectile_mass import (
    ProjectileMassConfig,
    estimate_projectile_mass,
)
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_exploration import (
    AbilityExplorationConfig,
    AbilityExplorationResult,
    expand_ability_launches,
)
from yeet.planning.ability_planner import (
    AbilityWorldPlanningResult,
    plan_world_abilities,
)
from yeet.planning.ability_search import AbilitySearchConfig
from yeet.planning.world_planner import WorldPlanner
from yeet.world.state import WorldState


@dataclass(frozen=True, slots=True)
class ExploratoryWorldPlanningResult:
    world: AbilityWorldPlanningResult
    exploration: AbilityExplorationResult


def plan_world_exploratory(
    planner: WorldPlanner,
    state: WorldState,
    *,
    ground_y: float,
    max_launches: int = 8,
    config: AbilitySearchConfig | None = None,
    exploration_config: AbilityExplorationConfig | None = None,
    prediction_config: AbilityPredictionConfig | None = None,
    mass_config: ProjectileMassConfig | None = None,
) -> ExploratoryWorldPlanningResult:
    world = plan_world_abilities(
        planner,
        state,
        ground_y=ground_y,
        max_launches=max_launches,
        config=config,
        prediction_config=prediction_config,
        mass_config=mass_config,
    )

    bird = state.loaded_bird

    if bird is None:
        raise ValueError("Missing loaded bird")

    ordinary = world.ordinary

    graph = build_support_graph(
        ordinary.considered_blocks,
        state.pigs,
        ground_y=ordinary.ground_y,
    )

    effective_mass_config = mass_config or ProjectileMassConfig(
        reference_mass=planner.config.projectile_mass,
    )

    projectile_mass = estimate_projectile_mass(
        bird.species,
        ordinary.radius,
        effective_mass_config,
    )

    exploration = expand_ability_launches(
        world.abilities,
        ordinary.planning.ranking,
        graph,
        ordinary.coordinates,
        planner.launch_model,
        planner.position_model,
        world.ability,
        gravity=planner.gravity,
        ground_y=ordinary.ground_y,
        projectile_mass=projectile_mass,
        radius=ordinary.radius,
        domain=planner.domain,
        config=config,
        exploration_config=exploration_config,
        prediction_config=prediction_config,
    )

    return ExploratoryWorldPlanningResult(
        world=world,
        exploration=exploration,
    )
