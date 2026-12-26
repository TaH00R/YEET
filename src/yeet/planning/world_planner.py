from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from yeet.physics.collision import CollisionBox
from yeet.physics.launch_model import LaunchModel
from yeet.physics.projectile_mass import (
    ProjectileMassConfig,
    estimate_projectile_mass,
)
from yeet.physics.shot_planner import LaunchPositionModel, ShotDomain
from yeet.physics.support_graph import build_support_graph
from yeet.planning.breach import BreachField
from yeet.planning.path_risk import breakable_blocks
from yeet.planning.planner import PlanningResult, plan_level
from yeet.world.abilities import BirdSpecies
from yeet.world.entities import Block
from yeet.world.geometry import SlingshotCoordinates
from yeet.world.state import WorldState

MINIMUM_MASS_RATIO = 0.16
SPECIES_DENSITY = ((BirdSpecies.BLUES, 0.45),)
COLLISION_EXTENT = MappingProxyType({BirdSpecies.BLUES: 7.5})


@dataclass(frozen=True, slots=True)
class WorldPlannerConfig:
    min_block_score: float = 0.70
    structure_margin: float = 0.15
    max_blocks: int = 128
    support_gap_ratio: float = 0.015
    projectile_mass: float = 10.0
    scale_projectile_mass: bool = False
    min_radius: float = 2.0
    max_radius: float = 40.0

    def __post_init__(self):
        if not 0 <= self.min_block_score <= 1:
            raise ValueError("Invalid block score")

        if not 0 < self.structure_margin <= 1:
            raise ValueError("Invalid structure margin")

        if not 0 <= self.support_gap_ratio <= 1:
            raise ValueError("Invalid support gap")

        if self.max_blocks < 1:
            raise ValueError("Invalid block limit")

        if not isfinite(self.projectile_mass) or self.projectile_mass <= 0:
            raise ValueError("Invalid projectile mass")

        if not 0 < self.min_radius <= self.max_radius:
            raise ValueError("Invalid radius limits")


@dataclass(frozen=True, slots=True)
class WorldPlanningResult:
    planning: PlanningResult
    coordinates: SlingshotCoordinates
    ground_y: float
    radius: float
    considered_blocks: tuple[Block, ...]
    rejected_blocks: int
    projectile_mass: float = 10.0
    breach: BreachField | None = None
    terrain: tuple[CollisionBox, ...] = ()

    @property
    def best(self):
        return self.planning.best

    @property
    def productive(self) -> bool:
        return self.planning.productive


def connected_overhead(selected, overhead, gap):
    connected = []
    frontier = list(selected)
    remaining = list(overhead)

    while frontier and remaining:
        reached = [
            block
            for block in remaining
            if any(
                block.bbox.x <= support.bbox.right
                and block.bbox.right >= support.bbox.x
                and block.bbox.y - gap <= support.bbox.bottom
                and block.bbox.bottom + gap >= support.bbox.y
                for support in frontier
            )
        ]
        identifiers = {block.id for block in reached}
        remaining = [block for block in remaining if block.id not in identifiers]
        connected.extend(reached)
        frontier = reached

    return connected


def select_blocks(
    state: WorldState,
    config: WorldPlannerConfig,
) -> tuple[Block, ...]:
    if not state.pigs or state.slingshot is None:
        return ()

    margin = state.frame_size.width * config.structure_margin

    right = max(pig.bbox.right for pig in state.pigs) + margin

    vertical_margin = state.frame_size.height * 0.10

    top = min(pig.bbox.y for pig in state.pigs) - vertical_margin

    anchor = state.slingshot.anchor

    nearby = [
        block
        for block in state.blocks
        if (
            block.score >= config.min_block_score
            and block.center.x > anchor.x
            and block.center.x > state.slingshot.bbox.right
            and block.bbox.x <= right
            and not any(
                block.bbox.intersection_area(bird.bbox) >= block.bbox.area * 0.50
                for bird in state.birds
            )
        )
    ]

    candidates = [block for block in nearby if block.center.y >= top]

    candidates.extend(
        connected_overhead(
            candidates,
            [block for block in nearby if block.center.y < top],
            state.frame_size.height * config.support_gap_ratio,
        )
    )

    candidates.sort(
        key=lambda block: (
            -block.score,
            min(block.center.distance_to(pig.center) for pig in state.pigs),
            block.id,
        )
    )

    return tuple(candidates[: config.max_blocks])


class WorldPlanner:
    def __init__(
        self,
        launch_model: LaunchModel,
        position_model: LaunchPositionModel,
        gravity: float,
        domain: ShotDomain | None = None,
        config: WorldPlannerConfig | None = None,
    ) -> None:
        if not isfinite(gravity) or gravity <= 0:
            raise ValueError("Invalid gravity")

        self.launch_model = launch_model
        self.position_model = position_model
        self.gravity = gravity
        self.domain = domain
        self.config = config or WorldPlannerConfig()

    def plan(
        self,
        state: WorldState,
        *,
        ground_y: float,
        terrain: tuple[CollisionBox, ...] = (),
    ) -> WorldPlanningResult:
        if not state.ready_to_plan:
            raise ValueError("World is not ready for planning")

        if not isfinite(ground_y):
            raise ValueError("Invalid ground position")

        if not 0 <= ground_y < state.frame_size.height:
            raise ValueError("Ground outside frame")

        slingshot = state.slingshot
        bird = state.loaded_bird

        if slingshot is None or bird is None:
            raise ValueError("Missing slingshot or loaded bird")

        coordinates = SlingshotCoordinates(
            origin=slingshot.anchor,
            scale=1.0,
        )

        radius = (
            min(
                bird.bbox.width,
                bird.bbox.height,
            )
            / 2
        )

        radius = max(
            self.config.min_radius,
            min(
                self.config.max_radius,
                COLLISION_EXTENT.get(bird.species, radius),
                radius,
            ),
        )

        projectile_mass = self.config.projectile_mass

        if self.config.scale_projectile_mass:
            projectile_mass = estimate_projectile_mass(
                bird.species,
                radius,
                ProjectileMassConfig(
                    reference_mass=projectile_mass,
                    minimum_ratio=MINIMUM_MASS_RATIO,
                    species_density=SPECIES_DENSITY,
                ),
            )

        blocks = select_blocks(
            state,
            self.config,
        )

        graph = build_support_graph(
            blocks,
            state.pigs,
            ground_y=ground_y,
        )

        breach = BreachField(
            graph.entities.values(),
            coordinates,
            radius,
            bird.species,
            graph.indestructible,
            terrain=terrain,
        )

        result = plan_level(
            graph=graph,
            coordinates=coordinates,
            launch_model=self.launch_model,
            position_model=self.position_model,
            gravity=self.gravity,
            ground_y=ground_y,
            projectile_mass=projectile_mass,
            radius=radius,
            domain=self.domain,
            breakable=breakable_blocks(bird.species, blocks),
            breach=breach,
            terrain=terrain,
        )

        return WorldPlanningResult(
            planning=result,
            coordinates=coordinates,
            ground_y=ground_y,
            radius=radius,
            considered_blocks=blocks,
            rejected_blocks=len(state.blocks) - len(blocks),
            terrain=terrain,
            projectile_mass=projectile_mass,
            breach=breach,
        )
