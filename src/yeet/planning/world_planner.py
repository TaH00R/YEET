from dataclasses import dataclass
from math import isfinite

from yeet.physics.launch_model import LaunchModel
from yeet.physics.shot_planner import LaunchPositionModel, ShotDomain
from yeet.physics.support_graph import build_support_graph
from yeet.planning.planner import PlanningResult, plan_level
from yeet.world.entities import Block
from yeet.world.geometry import SlingshotCoordinates
from yeet.world.state import WorldState


@dataclass(frozen=True, slots=True)
class WorldPlannerConfig:
    min_block_score: float = 0.70
    structure_margin: float = 0.15
    max_blocks: int = 128
    projectile_mass: float = 10.0
    min_radius: float = 2.0
    max_radius: float = 40.0

    def __post_init__(self):
        if not 0 <= self.min_block_score <= 1:
            raise ValueError("Invalid block score")

        if not 0 < self.structure_margin <= 1:
            raise ValueError("Invalid structure margin")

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

    @property
    def best(self):
        return self.planning.best

    @property
    def productive(self) -> bool:
        return self.planning.productive


def select_blocks(
    state: WorldState,
    config: WorldPlannerConfig,
) -> tuple[Block, ...]:
    if not state.pigs or state.slingshot is None:
        return ()

    margin = state.frame_size.width * config.structure_margin

    left = min(pig.bbox.x for pig in state.pigs) - margin
    right = max(pig.bbox.right for pig in state.pigs) + margin

    vertical_margin = state.frame_size.height * 0.10

    top = min(pig.bbox.y for pig in state.pigs) - vertical_margin

    anchor = state.slingshot.anchor

    candidates = [
        block
        for block in state.blocks
        if (
            block.score >= config.min_block_score
            and block.center.x > anchor.x
            and block.center.y >= top
            and block.bbox.right >= left
            and block.bbox.x <= right
        )
    ]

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
            min(self.config.max_radius, radius),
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

        result = plan_level(
            graph=graph,
            coordinates=coordinates,
            launch_model=self.launch_model,
            position_model=self.position_model,
            gravity=self.gravity,
            ground_y=ground_y,
            projectile_mass=self.config.projectile_mass,
            radius=radius,
            domain=self.domain,
        )

        return WorldPlanningResult(
            planning=result,
            coordinates=coordinates,
            ground_y=ground_y,
            radius=radius,
            considered_blocks=blocks,
            rejected_blocks=len(state.blocks) - len(blocks),
        )
