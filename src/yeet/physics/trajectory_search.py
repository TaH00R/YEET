from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil, isfinite

from yeet.physics.collision import CollisionBox, CollisionScene
from yeet.physics.collision_planner import (
    CollisionAwareShot,
    evaluate_collision_aware_shot,
)
from yeet.physics.launch_model import LaunchModel
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotDomain,
)
from yeet.world.geometry import Point

SWEEP_EXTENT = 15


@dataclass(frozen=True, slots=True)
class SearchConfig:
    coarse_step: float = 2.0
    refinement_steps: tuple[float, ...] = (
        0.5,
        0.1,
        0.02,
        0.005,
    )
    refinement_radius: int = 3
    beam_width: int = 8
    max_results: int = 5
    minimum_separation: float = 3.0
    hit_tolerance: float = 5.0

    def __post_init__(self):
        if not isfinite(self.coarse_step) or self.coarse_step <= 0:
            raise ValueError("Invalid coarse step")

        previous = self.coarse_step

        for step in self.refinement_steps:
            if not isfinite(step) or not 0 < step < previous:
                raise ValueError("Invalid refinement steps")

            previous = step

        if self.refinement_radius < 1:
            raise ValueError("Invalid refinement radius")

        if self.beam_width < 1:
            raise ValueError("Invalid beam width")

        if not 1 <= self.max_results <= self.beam_width:
            raise ValueError("Invalid result count")

        if not isfinite(self.minimum_separation) or self.minimum_separation < 0:
            raise ValueError("Invalid minimum separation")

        if not isfinite(self.hit_tolerance) or self.hit_tolerance < 0:
            raise ValueError("Invalid hit tolerance")


@dataclass(frozen=True, slots=True)
class SearchResult:
    candidates: tuple[CollisionAwareShot, ...]
    evaluated: int
    valid: int
    blocked: int
    hit_tolerance: float

    @property
    def best(self) -> CollisionAwareShot | None:
        return self.candidates[0] if self.candidates else None

    @property
    def hits(self) -> tuple[CollisionAwareShot, ...]:
        return tuple(
            candidate
            for candidate in self.candidates
            if candidate.plan.miss_distance <= self.hit_tolerance
        )

    @property
    def reachable(self) -> bool:
        return bool(self.hits)


def _grid(
    lower: float,
    upper: float,
    step: float,
) -> list[float]:
    count = int((upper - lower) / step)

    values = [lower + index * step for index in range(count + 1)]

    if values[-1] < upper:
        values.append(upper)

    return values


def _rank(
    candidate: CollisionAwareShot,
) -> tuple[float, float, float, float]:
    return (
        candidate.plan.miss_distance,
        candidate.plan.flight_time,
        candidate.plan.distance,
        candidate.plan.angle,
    )


def _select_diverse(
    candidates: Sequence[CollisionAwareShot],
    limit: int,
    separation: float,
) -> list[CollisionAwareShot]:
    selected = []

    for candidate in sorted(candidates, key=_rank):
        if any(
            abs(candidate.plan.distance - other.plan.distance) < separation
            and abs(candidate.plan.angle - other.plan.angle) < separation
            for other in selected
        ):
            continue

        selected.append(candidate)

        if len(selected) >= limit:
            break

    return selected


def _clear_alternative(
    result: CollisionAwareShot,
    candidates: Sequence[CollisionAwareShot],
    tolerance: float,
    is_clear: Callable[[CollisionAwareShot], bool],
) -> CollisionAwareShot:
    if is_clear(result):
        return result

    alternatives = (
        candidate
        for candidate in sorted(candidates, key=_rank)
        if candidate.plan.miss_distance <= tolerance
    )

    return next(filter(is_clear, alternatives), result)


def search_trajectories(
    target: Point,
    launch_model: LaunchModel,
    position_model: LaunchPositionModel,
    gravity: float,
    obstacles: Sequence[CollisionBox] = (),
    radius: float = 0,
    domain: ShotDomain | None = None,
    config: SearchConfig = SearchConfig(),
    is_clear: Callable[[CollisionAwareShot], bool] | None = None,
    clear_tolerance: float = 0,
) -> SearchResult:
    if domain is None:
        domain = ShotDomain()

    if not all(isfinite(value) for value in target.as_tuple()):
        raise ValueError("Target must be finite")

    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Invalid gravity")

    if not isfinite(radius) or radius < 0:
        raise ValueError("Invalid bird radius")

    scene = CollisionScene(obstacles, radius)

    visited: set[tuple[float, float]] = set()
    candidates: list[CollisionAwareShot] = []
    obstructed: list[CollisionAwareShot] = []

    evaluated = 0
    valid = 0
    blocked = 0

    def consider(distance: float, angle: float) -> None:
        nonlocal evaluated, valid, blocked

        if not (domain.minimum_distance <= distance <= domain.maximum_distance):
            return

        if not (domain.minimum_angle <= angle <= domain.maximum_angle):
            return

        key = (
            round(distance, 10),
            round(angle, 10),
        )

        if key in visited:
            return

        visited.add(key)
        evaluated += 1

        candidate = evaluate_collision_aware_shot(
            target,
            distance,
            angle,
            launch_model,
            position_model,
            gravity,
            (),
            radius,
            scene=scene,
        )

        if candidate is None:
            return

        valid += 1

        if candidate.blocked:
            blocked += 1
            obstructed.append(candidate)
            return

        candidates.append(candidate)

    for distance in _grid(
        domain.minimum_distance,
        domain.maximum_distance,
        config.coarse_step,
    ):
        for angle in _grid(
            domain.minimum_angle,
            domain.maximum_angle,
            config.coarse_step,
        ):
            consider(distance, angle)

    def select_beam() -> list[CollisionAwareShot]:
        return [
            shot
            for group in (candidates, obstructed)
            for shot in _select_diverse(
                group,
                config.beam_width,
                config.minimum_separation,
            )
        ]

    def sweep_neighborhood(center: CollisionAwareShot) -> None:
        step = max(
            min(config.refinement_steps, default=config.coarse_step),
            config.minimum_separation / SWEEP_EXTENT,
        )
        extent = ceil(config.minimum_separation / step)

        for dx in range(-extent, extent + 1):
            for da in range(-extent, extent + 1):
                consider(
                    center.plan.distance + dx * step,
                    center.plan.angle + da * step,
                )

    beam = select_beam()

    for step in config.refinement_steps:
        for center in beam:
            for dx in range(
                -config.refinement_radius,
                config.refinement_radius + 1,
            ):
                for da in range(
                    -config.refinement_radius,
                    config.refinement_radius + 1,
                ):
                    consider(
                        center.plan.distance + dx * step,
                        center.plan.angle + da * step,
                    )

        beam = select_beam()

    results = _select_diverse(
        candidates,
        config.max_results,
        config.minimum_separation,
    )

    if is_clear is not None:
        for result in results:
            if result.plan.miss_distance > clear_tolerance or is_clear(result):
                continue

            if _clear_alternative(result, candidates, clear_tolerance, is_clear) is (
                result
            ):
                sweep_neighborhood(result)

        results = [
            _clear_alternative(
                result,
                candidates,
                clear_tolerance,
                is_clear,
            )
            for result in results
        ]

    return SearchResult(
        candidates=tuple(results),
        evaluated=evaluated,
        valid=valid,
        blocked=blocked,
        hit_tolerance=config.hit_tolerance,
    )
