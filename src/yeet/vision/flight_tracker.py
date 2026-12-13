from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import hypot, isfinite

import cv2
import numpy as np
from numpy.typing import NDArray

from yeet.physics import (
    TrajectoryObservation,
    fit_fixed_gravity,
)
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class BirdCandidate:
    position: Point
    area: float


@dataclass(frozen=True, slots=True)
class TrackingFrame:
    index: int
    time: float
    candidates: tuple[BirdCandidate, ...]


@dataclass(frozen=True, slots=True)
class TrackedBird:
    index: int
    time: float
    position: Point


@dataclass(frozen=True, slots=True)
class TrackingResult:
    observations: tuple[TrackedBird, ...]
    rmse: float
    duration: float
    coverage: float


def detect_red_birds(
    image: NDArray[np.uint8],
    min_area: int = 40,
    max_area: int = 5000,
) -> tuple[BirdCandidate, ...]:
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    lower_red = cv2.inRange(
        hsv,
        np.array([0, 100, 70], dtype=np.uint8),
        np.array([12, 255, 255], dtype=np.uint8),
    )

    upper_red = cv2.inRange(
        hsv,
        np.array([165, 100, 70], dtype=np.uint8),
        np.array([179, 255, 255], dtype=np.uint8),
    )

    mask = cv2.bitwise_or(
        lower_red,
        upper_red,
    )

    kernel = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
    )

    count, _, stats, centers = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    candidates = []

    for index in range(1, count):
        _, _, width, height, area = stats[index]

        if not min_area <= area <= max_area:
            continue

        ratio = width / height

        if not 0.4 <= ratio <= 2.5:
            continue

        fill = area / (width * height)

        if fill < 0.25:
            continue

        x, y = centers[index]

        candidates.append(
            BirdCandidate(
                position=Point(float(x), float(y)),
                area=float(area),
            )
        )

    return tuple(candidates)


def _predict(
    origin: Point,
    velocity: Point,
    gravity: float,
    time: float,
) -> Point:
    return Point(
        origin.x + velocity.x * time,
        origin.y + velocity.y * time + 0.5 * gravity * time**2,
    )


def _distance(first: Point, second: Point) -> float:
    return hypot(
        first.x - second.x,
        first.y - second.y,
    )


def _follow(
    frames,
    reference,
    origin,
    velocity,
    gravity,
    tolerance,
    max_gap,
):
    observations = []
    last_time = reference
    started = False

    for frame in frames:
        elapsed = frame.time - reference

        if elapsed < 0:
            continue

        if started and frame.time - last_time > max_gap:
            break

        predicted = _predict(
            origin,
            velocity,
            gravity,
            elapsed,
        )

        if not frame.candidates:
            continue

        candidate = min(
            frame.candidates,
            key=lambda item: _distance(
                item.position,
                predicted,
            ),
        )

        error = _distance(
            candidate.position,
            predicted,
        )

        if error > tolerance:
            continue

        observations.append(
            TrackedBird(
                frame.index,
                frame.time,
                candidate.position,
            )
        )

        last_time = frame.time
        started = True

    return tuple(observations)


def _fit(observations, gravity):
    return fit_fixed_gravity(
        tuple(
            TrajectoryObservation(
                item.time,
                Point(
                    item.position.x,
                    -item.position.y,
                ),
            )
            for item in observations
        ),
        gravity,
    )


def track_flight(
    frames: Sequence[TrackingFrame],
    release: Point,
    release_time: float,
    gravity: float,
    tolerance: float = 12,
    min_samples: int = 5,
) -> TrackingResult:
    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Gravity must be positive")

    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive")

    if min_samples < 3:
        raise ValueError("At least three samples are required")

    frames = tuple(
        sorted(
            (frame for frame in frames if frame.time > release_time),
            key=lambda frame: frame.time,
        )
    )

    if len(frames) < min_samples:
        raise ValueError("Insufficient flight frames")

    seeds = tuple(frame for frame in frames if frame.time - release_time <= 0.5)

    best = ()
    best_score = float("-inf")

    for first in seeds:
        for second in frames:
            dt = second.time - first.time

            if dt < 0.1:
                continue

            if dt > 0.35:
                break

            for a in first.candidates:
                if _distance(a.position, release) > 250:
                    continue

                for b in second.candidates:
                    vx = (b.position.x - a.position.x) / dt

                    vy = (b.position.y - a.position.y - 0.5 * gravity * dt**2) / dt

                    speed = hypot(vx, vy)

                    if not 50 <= speed <= 1200:
                        continue

                    if vx <= 0:
                        continue

                    elapsed = first.time - release_time

                    inferred_release = _predict(
                        a.position,
                        Point(vx, vy),
                        gravity,
                        -elapsed,
                    )

                    release_error = _distance(
                        inferred_release,
                        release,
                    )

                    if release_error > 100:
                        continue

                    observations = _follow(
                        frames,
                        first.time,
                        a.position,
                        Point(vx, vy),
                        gravity,
                        tolerance * 2,
                        0.3,
                    )

                    if len(observations) < min_samples:
                        continue

                    result = _fit(
                        observations,
                        gravity,
                    )

                    score = len(observations) - result.rmse - release_error * 0.05

                    if score > best_score:
                        best = observations
                        best_score = score

    if len(best) < min_samples:
        raise ValueError("No reliable bird trajectory found")

    for _ in range(3):
        result = _fit(best, gravity)

        origin = result.projectile.origin
        velocity = result.projectile.velocity

        refined = _follow(
            frames,
            result.reference_time,
            Point(origin.x, -origin.y),
            Point(velocity.x, -velocity.y),
            gravity,
            tolerance,
            0.25,
        )

        if len(refined) < min_samples:
            break

        best = refined

    result = _fit(best, gravity)

    duration = best[-1].time - best[0].time

    eligible = sum(best[0].time <= frame.time <= best[-1].time for frame in frames)

    if duration < 0.15:
        raise ValueError("Tracked flight is too short")

    gaps = tuple(current.time - previous.time for previous, current in pairwise(best))

    if gaps and max(gaps) > 0.3:
        raise ValueError("Tracked trajectory is discontinuous")

    return TrackingResult(
        observations=best,
        rmse=result.rmse,
        duration=duration,
        coverage=len(best) / eligible,
    )
