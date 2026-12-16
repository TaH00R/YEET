from dataclasses import dataclass
from math import isfinite
from time import perf_counter

from yeet.physics.dynamic_destruction import DynamicDestruction
from yeet.physics.simulation_adapter import build_shot_world
from yeet.physics.simulation_config import SimulationConfig


@dataclass(frozen=True, slots=True)
class DynamicRankingConfig:
    shortlist_size: int = 5
    aftermath_seconds: float = 1.5
    maximum_duration: float = 6.0
    distance_separation: float = 2.0
    angle_separation: float = 1.0
    dynamic_weight: float = 0.7
    completion_bonus: float = 10000.0

    def __post_init__(self):
        if type(self.shortlist_size) is not int or self.shortlist_size < 1:
            raise ValueError("Invalid shortlist size")

        for value in (
            self.aftermath_seconds,
            self.maximum_duration,
            self.distance_separation,
            self.angle_separation,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid ranking parameter")

        if not 0 <= self.dynamic_weight <= 1:
            raise ValueError("Invalid dynamic weight")

        if not isfinite(self.completion_bonus) or self.completion_bonus < 0:
            raise ValueError("Invalid completion bonus")


@dataclass(frozen=True, slots=True)
class DynamicShotEvaluation:
    analytical: object
    eliminated_pigs: frozenset[int]
    destroyed_blocks: frozenset[int]
    dynamic_reward: float
    dynamic_utility: float
    combined_utility: float
    runtime_ms: float
    simulation_duration: float
    reliable: bool

    @property
    def candidate(self):
        return self.analytical.candidate

    def to_dict(self):
        return {
            "candidate_id": self.candidate.candidate_id,
            "target_id": self.candidate.target_id,
            "distance": self.candidate.pullback_distance,
            "angle": self.candidate.pullback_angle,
            "analytical_utility": self.analytical.utility,
            "dynamic_reward": self.dynamic_reward,
            "dynamic_utility": self.dynamic_utility,
            "combined_utility": self.combined_utility,
            "eliminated_pigs": sorted(self.eliminated_pigs),
            "destroyed_blocks": sorted(self.destroyed_blocks),
            "runtime_ms": self.runtime_ms,
            "simulation_duration": self.simulation_duration,
            "reliable": self.reliable,
        }


@dataclass(frozen=True, slots=True)
class DynamicRankingResult:
    evaluations: tuple[DynamicShotEvaluation, ...]
    baseline_removed: frozenset[int]
    baseline_runtime_ms: float
    runtime_ms: float

    @property
    def best(self):
        return self.evaluations[0] if self.evaluations else None

    def to_dict(self):
        return {
            "baseline_removed": sorted(self.baseline_removed),
            "baseline_runtime_ms": self.baseline_runtime_ms,
            "runtime_ms": self.runtime_ms,
            "evaluations": [item.to_dict() for item in self.evaluations],
        }


def similar_candidates(first, second, config):
    return (
        first.target_id == second.target_id
        and abs(first.pullback_distance - second.pullback_distance)
        < config.distance_separation
        and abs(first.pullback_angle - second.pullback_angle) < config.angle_separation
    )


def select_shortlist(evaluations, config):
    ordered = sorted(
        evaluations,
        key=lambda item: item.utility,
        reverse=True,
    )

    selected = []
    seen_targets = set()

    for evaluation in ordered:
        candidate = evaluation.candidate

        if candidate.target_id is None:
            continue

        if candidate.target_id in seen_targets:
            continue

        selected.append(evaluation)
        seen_targets.add(candidate.target_id)

        if len(selected) >= config.shortlist_size:
            return tuple(selected)

    for evaluation in ordered:
        candidate = evaluation.candidate

        if candidate.target_id is None:
            continue

        if any(
            similar_candidates(
                candidate,
                previous.candidate,
                config,
            )
            for previous in selected
        ):
            continue

        selected.append(evaluation)

        if len(selected) >= config.shortlist_size:
            break

    return tuple(selected)


def shot_duration(candidate, config):
    return min(
        config.maximum_duration,
        candidate.flight_time + config.aftermath_seconds,
    )


def dynamic_utility(
    eliminated,
    destroyed,
    all_pigs,
    flight_time,
    config,
):
    reward = 5000 * len(eliminated) + 500 * len(destroyed)

    completed = bool(all_pigs) and all_pigs <= eliminated

    utility = reward - 25 * flight_time

    if completed:
        utility += config.completion_bonus

    return reward, utility


def rank_dynamic_evaluations(evaluations):
    return tuple(
        sorted(
            evaluations,
            key=lambda item: (
                item.combined_utility,
                item.analytical.utility,
                -item.candidate.candidate_id,
            ),
            reverse=True,
        )
    )


def rerank_dynamic(
    scene,
    evaluations,
    launch_model,
    position_model,
    radius,
    *,
    gravity=233.456866,
    config=None,
    simulation_config=None,
):
    config = config or DynamicRankingConfig()

    simulation_config = simulation_config or SimulationConfig(gravity=gravity)

    shortlist = select_shortlist(
        evaluations,
        config,
    )

    if not shortlist:
        return DynamicRankingResult(
            evaluations=(),
            baseline_removed=frozenset(),
            baseline_runtime_ms=0.0,
            runtime_ms=0.0,
        )

    started = perf_counter()

    duration = max(shot_duration(item.candidate, config) for item in shortlist)

    baseline_started = perf_counter()

    baseline = DynamicDestruction(
        scene.create_world(simulation_config),
        scene.entities,
    ).simulate(duration)

    baseline_runtime = (perf_counter() - baseline_started) * 1000

    results = []

    for evaluation in shortlist:
        candidate = evaluation.candidate

        shot_started = perf_counter()

        world = build_shot_world(
            scene,
            candidate,
            launch_model,
            position_model,
            radius,
            simulation_config,
        )

        result = DynamicDestruction(
            world,
            scene.entities,
        ).simulate(duration)

        eliminated = result.eliminated_pigs - baseline.eliminated_pigs

        destroyed = result.destroyed_blocks - baseline.destroyed_blocks

        reward, utility = dynamic_utility(
            eliminated,
            destroyed,
            scene.pig_ids,
            candidate.flight_time,
            config,
        )

        reliable = (
            not result.simulation.substep_limit_reached
            and not baseline.simulation.substep_limit_reached
            and not baseline.removed_ids
            and duration >= candidate.flight_time
        )

        weight = config.dynamic_weight if reliable else 0.0

        combined = (1 - weight) * evaluation.utility + weight * utility

        results.append(
            DynamicShotEvaluation(
                analytical=evaluation,
                eliminated_pigs=eliminated,
                destroyed_blocks=destroyed,
                dynamic_reward=reward,
                dynamic_utility=utility,
                combined_utility=combined,
                runtime_ms=(perf_counter() - shot_started) * 1000,
                simulation_duration=duration,
                reliable=reliable,
            )
        )

    if any(not item.reliable for item in results):
        from dataclasses import replace

        results = [
            replace(
                item,
                combined_utility=item.analytical.utility,
            )
            for item in results
        ]

    return DynamicRankingResult(
        evaluations=rank_dynamic_evaluations(results),
        baseline_removed=baseline.removed_ids,
        baseline_runtime_ms=baseline_runtime,
        runtime_ms=(perf_counter() - started) * 1000,
    )
