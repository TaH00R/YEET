from dataclasses import dataclass
from math import ceil

import numpy as np

from yeet.physics.ability_prediction import AbilityPredictionConfig
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class SplitSearchConfig:
    distance_step: float = 2.0
    angle_step: float = 2.0
    time_step: float = 0.05
    timing_tolerance: float = 0.04
    max_proposals: int = 16
    minimum_hits: int = 2

    def __post_init__(self):
        if min(self.distance_step, self.angle_step, self.time_step) <= 0:
            raise ValueError("Invalid split search step")

        if self.timing_tolerance < 0:
            raise ValueError("Invalid timing tolerance")

        if self.max_proposals < 1 or not 1 <= self.minimum_hits <= 3:
            raise ValueError("Invalid split search limits")


def _steps(lower, upper, step):
    return np.linspace(lower, upper, max(2, ceil((upper - lower) / step) + 1))


def branch_hits(origin, velocity, gravity, times, targets, radius, prediction):
    ox, oy = origin[:, None, 0], origin[:, None, 1]
    vx, vy = velocity[:, None, 0], velocity[:, None, 1]

    x = ox + vx * times
    y = oy + vy * times - 0.5 * gravity * times**2
    wy = vy - gravity * times
    wx = np.broadcast_to(vx, wy.shape)

    speed = np.maximum(np.hypot(wx, wy), 1e-8)
    nx, ny = -wy / speed, wx / speed

    hits = np.zeros((*x.shape, len(targets)), dtype=np.int64)

    for side in (-1, 0, 1):
        px = x + side * prediction.split_spawn_offset * nx
        py = y + side * prediction.split_spawn_offset * ny
        qx = wx + side * prediction.split_kick_speed * nx
        qy = wy + side * prediction.split_kick_speed * ny

        for index, (left, right, bottom, top) in enumerate(targets):
            level = (bottom + top) / 2
            drop = qy**2 + 2 * gravity * (py - level)

            flight = (qy + np.sqrt(np.maximum(drop, 0.0))) / gravity
            landing = px + qx * flight

            hits[..., index] += (
                (drop > 0)
                & (flight > 0)
                & (landing >= left - radius)
                & (landing <= right + radius)
            )

    return hits


def propose_split_launches(
    planner,
    pigs,
    coordinates,
    radius,
    *,
    minimum_activation,
    maximum_activation,
    config=None,
    prediction=None,
):
    config = config or SplitSearchConfig()
    prediction = prediction or AbilityPredictionConfig()
    domain = planner.domain

    if domain is None or not pigs:
        return ()

    targets = []

    for pig in pigs:
        box = pig.bbox
        first = coordinates.to_relative(Point(box.x, box.y))
        last = coordinates.to_relative(Point(box.x + box.width, box.y + box.height))
        targets.append((first.x, last.x, last.y, first.y))

    parameters = []
    origins = []
    velocities = []
    seen = set()

    for distance in _steps(
        domain.minimum_distance, domain.maximum_distance, config.distance_step
    ):
        for angle in _steps(
            domain.minimum_angle, domain.maximum_angle, config.angle_step
        ):
            theta = np.radians(angle)
            pullback = Point(
                float(distance * np.cos(theta)),
                float(distance * np.sin(theta)),
            )
            origin = planner.position_model.predict(pullback).as_tuple()
            velocity = planner.launch_model.predict(pullback).as_tuple()
            key = tuple(round(value, 6) for value in (*origin, *velocity))

            if velocity[0] <= 0 or key in seen:
                continue

            seen.add(key)
            parameters.append((float(distance), float(angle)))
            origins.append(origin)
            velocities.append(velocity)

    if not parameters:
        return ()

    times = _steps(minimum_activation, maximum_activation, config.time_step)

    hits = np.min(
        [
            branch_hits(
                np.array(origins),
                np.array(velocities),
                planner.gravity,
                times + shift,
                targets,
                radius,
                prediction,
            )
            for shift in (-config.timing_tolerance, 0.0, config.timing_tolerance)
        ],
        axis=0,
    )

    strongest = hits.max(axis=(1, 2))
    total = hits.sum(axis=2).max(axis=1)
    coverage = (hits.max(axis=2) >= config.minimum_hits).sum(axis=1)

    order = np.lexsort((-coverage, -total, -strongest))

    return tuple(
        parameters[index] for index in order if total[index] >= config.minimum_hits
    )[: config.max_proposals]
