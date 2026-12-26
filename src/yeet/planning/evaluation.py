from dataclasses import dataclass
from math import hypot, isfinite

from yeet.physics.destruction import (
    DestructionResult,
    simulate_destruction,
)
from yeet.physics.support_graph import SupportGraph
from yeet.planning.candidate import ShotCandidate
from yeet.world.entities import Pig


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    pig_reward: float = 5000.0
    block_reward: float = 500.0
    fallen_block_reward: float = 100.0
    fallen_pig_reward: float = 250.0
    completion_bonus: float = 10000.0
    flight_time_penalty: float = 25.0
    grazing_penalty: float = 250.0
    pig_access_bonus: float = 300.0
    pig_access_range: float = 4.0

    def __post_init__(self):
        for value in (
            self.pig_reward,
            self.block_reward,
            self.fallen_block_reward,
            self.fallen_pig_reward,
            self.completion_bonus,
            self.flight_time_penalty,
            self.grazing_penalty,
            self.pig_access_bonus,
            self.pig_access_range,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid evaluation weight")


DEFAULT_EVALUATION_CONFIG = EvaluationConfig()


@dataclass(frozen=True, slots=True)
class ShotEvaluation:
    candidate: ShotCandidate
    destruction: DestructionResult | None
    remaining_pigs: int
    eliminated_pigs: int
    destroyed_blocks: int
    fallen_blocks: int
    fallen_pigs: int
    level_completed: bool
    reward: float
    utility: float

    @property
    def elimination_fraction(self) -> float:
        total = self.remaining_pigs + self.eliminated_pigs

        if total == 0:
            return 0.0

        return self.eliminated_pigs / total


def pig_access(graph, target_id, pig_ids, reach):
    target = graph.entities[target_id].bbox
    best = 0.0

    for identifier in pig_ids:
        pig = graph.entities[identifier].bbox

        gap = hypot(
            max(0.0, pig.x - target.x - target.width, target.x - pig.x - pig.width),
            max(0.0, pig.y - target.y - target.height, target.y - pig.y - pig.height),
        )

        limit = reach * max(pig.width, pig.height)

        if limit > 0:
            best = max(best, 1.0 - gap / limit)

    return best


def evaluate_shot(
    graph: SupportGraph,
    candidate: ShotCandidate,
    ground_y: float,
    gravity: float,
    config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
) -> ShotEvaluation:
    if not isfinite(ground_y):
        raise ValueError("Invalid ground position")

    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Invalid gravity")

    pig_ids = frozenset(
        identifier
        for identifier, entity in graph.entities.items()
        if isinstance(entity, Pig)
    )

    destruction = None

    if candidate.target_id is not None:
        destruction = simulate_destruction(
            graph=graph,
            target_id=candidate.target_id,
            projectile_mass=candidate.projectile_mass,
            impact_speed=candidate.impact_speed,
            ground_y=ground_y,
            gravity=gravity,
        )

    eliminated = 0
    destroyed = 0
    fallen_blocks = 0
    fallen_pigs = 0

    if destruction is not None:
        eliminated = len(destruction.eliminated_pigs & pig_ids)

        destroyed = len(destruction.destroyed_blocks)

        fallen_blocks = len(destruction.fallen_blocks - destruction.destroyed_blocks)

        fallen_pigs = len(destruction.fallen_pigs - destruction.eliminated_pigs)

    remaining = len(pig_ids) - eliminated

    completed = bool(pig_ids) and remaining == 0

    reward = (
        config.pig_reward * eliminated
        + config.block_reward * destroyed
        + config.fallen_block_reward * fallen_blocks
        + config.fallen_pig_reward * fallen_pigs
    )

    utility = reward

    if completed:
        utility += config.completion_bonus

    utility -= config.flight_time_penalty * candidate.flight_time

    if reward > 0 and eliminated == 0 and pig_ids:
        utility += config.pig_access_bonus * pig_access(
            graph,
            candidate.target_id,
            pig_ids,
            config.pig_access_range,
        )

    if candidate.grazing:
        utility -= config.grazing_penalty

    return ShotEvaluation(
        candidate=candidate,
        destruction=destruction,
        remaining_pigs=remaining,
        eliminated_pigs=eliminated,
        destroyed_blocks=destroyed,
        fallen_blocks=fallen_blocks,
        fallen_pigs=fallen_pigs,
        level_completed=completed,
        reward=reward,
        utility=utility,
    )
