from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from yeet.planning.contextual_memory import (
    ContextualShotMemory,
    SceneObjectKind,
    SceneState,
    ShotAction,
    relative_object,
)
from yeet.planning.evaluation import ShotEvaluation
from yeet.world.inventory import BirdInventory
from yeet.world.persistent import PersistentWorldModel
from yeet.world.state import WorldState
from yeet.world.view_transform import normalize_world


def scene_from_world(state: WorldState, level_id: str, available: int) -> SceneState:
    sling = state.slingshot
    bird = state.loaded_bird
    if sling is None or bird is None:
        raise ValueError("Missing slingshot or loaded bird")
    objects = tuple(
        relative_object(
            SceneObjectKind.PIG,
            pig.variant.value,
            pig.center,
            pig.bbox.width,
            pig.bbox.height,
            sling.anchor,
            sling.scale,
        )
        for pig in state.pigs
    ) + tuple(
        relative_object(
            SceneObjectKind.BLOCK,
            block.material.value,
            block.center,
            block.bbox.width,
            block.bbox.height,
            sling.anchor,
            sling.scale,
        )
        for block in state.blocks
    )
    return SceneState(level_id, bird.species.value, available, objects)


@dataclass(frozen=True, slots=True)
class ShadowRank:
    candidate_id: int
    distance: float
    angle: float
    physics: float
    expected_reward: float | None
    repeat_penalty: float
    support: int
    combined: float


def rank_shadow(
    scene: SceneState,
    evaluations: Sequence[ShotEvaluation],
    memory: ContextualShotMemory,
    *,
    physics_scale: float = 5000.0,
    experience_weight: float = 0.25,
) -> tuple[ShadowRank, ...]:
    if not isfinite(physics_scale) or physics_scale <= 0:
        raise ValueError("Invalid physics scale")
    if not isfinite(experience_weight) or experience_weight < 0:
        raise ValueError("Invalid experience weight")
    actions = tuple(
        ShotAction(
            item.candidate.pullback_distance,
            item.candidate.pullback_angle,
            scene.loaded_bird,
        )
        for item in evaluations
    )
    assessments = memory.assess_many(scene, actions)
    ranked = []
    for evaluation, action, assessment in zip(
        evaluations, actions, assessments, strict=True
    ):
        if not isfinite(evaluation.utility):
            raise ValueError("Invalid analytical utility")
        physics = evaluation.utility / physics_scale
        combined = physics + experience_weight * (
            (assessment.expected_reward or 0.0) - assessment.repeat_penalty
        )
        ranked.append(
            ShadowRank(
                evaluation.candidate.candidate_id,
                action.distance,
                action.angle,
                physics,
                assessment.expected_reward,
                assessment.repeat_penalty,
                assessment.support,
                combined,
            )
        )
    return tuple(sorted(ranked, key=lambda item: -item.combined))


class WorldShadow:
    def __init__(
        self, level_id: str, initial: WorldState, *, available: int | None = None
    ):
        if not initial.ready_to_plan or initial.slingshot is None:
            raise ValueError("Initial scene is not ready")
        observed = initial.birds_remaining
        supplied = available is not None
        if available is None:
            available = (
                observed if observed is not None else 1 + len(initial.waiting_birds)
            )
        if available <= 0:
            raise ValueError("No available birds")
        self.inventory = BirdInventory(available)
        self.inventory_source = (
            "operator"
            if supplied
            else "complete_perception"
            if observed is not None
            else "provisional"
        )
        self.scene = scene_from_world(initial, level_id, available)
        self.model = PersistentWorldModel()
        self.reference = initial
        self.latest = initial
        self.observe(initial)

    def observe(self, state: WorldState) -> None:
        reference = self.reference.slingshot
        sling = state.slingshot
        if (
            reference is None
            or sling is None
            or state.frame_size != self.reference.frame_size
        ):
            raise ValueError("Unaligned frame")
        if abs(sling.scale / reference.scale - 1.0) > 0.01:
            raise ValueError("Camera scale changed")
        if sling.anchor.distance_to(reference.anchor) > 3.0:
            raise ValueError("Camera anchor changed")
        if self.model.frame and (
            state.frame_id <= self.latest.frame_id
            or state.timestamp <= self.latest.timestamp
        ):
            raise ValueError("Observation is not newer")
        normalized = normalize_world(state, float(sling.anchor.y)).state
        dt = state.timestamp - self.latest.timestamp if self.model.frame else 1.0
        self.model.update(
            pigs=tuple(pig.observation for pig in normalized.pigs),
            birds=tuple(bird.observation for bird in normalized.birds),
            blocks=tuple(block.observation for block in normalized.blocks),
            dt=dt,
        )
        self.latest = state

    def to_dict(self) -> dict:
        snapshot = self.model.snapshot()
        return {
            "frames": snapshot.frame,
            "inventory_available": self.inventory.snapshot().available_count,
            "inventory_source": self.inventory_source,
            "observed_available": (
                self.latest.birds_remaining
                if self.latest.birds_remaining is not None
                else 1 + len(self.latest.waiting_birds)
                if self.latest.loaded_bird
                else None
            ),
            "raw_pigs": self.latest.pig_count,
            "visible_pigs": snapshot.visible_pigs,
            "estimated_pigs": snapshot.estimated_pigs,
            "raw_blocks": self.latest.block_count,
            "visible_blocks": snapshot.block_count.visible_count,
            "hidden": len(snapshot.hidden),
            "dormant": len(snapshot.dormant),
        }
