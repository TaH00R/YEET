from dataclasses import dataclass
from math import ceil, cos, inf, isfinite, radians, sin
from types import MappingProxyType

import numpy as np
from scipy.ndimage import uniform_filter

from yeet.physics.materials import properties_for
from yeet.world.abilities import BirdSpecies
from yeet.world.entities import Block, Material, Pig
from yeet.world.geometry import Point

SPECIES_RESISTANCE = MappingProxyType(
    {
        BirdSpecies.BLUES: MappingProxyType(
            {Material.ICE: 0.5, Material.WOOD: 2.0, Material.STONE: 2.0}
        ),
        BirdSpecies.CHUCK: MappingProxyType({Material.WOOD: 0.6}),
        BirdSpecies.BOMB: MappingProxyType({Material.STONE: 0.5}),
    }
)


@dataclass(frozen=True, slots=True)
class BreachConfig:
    cell: float = 2.0
    reference_speed: float = 450.0
    half_cost: float = 10.0
    aim_error: float = 1.0
    bonus: float = 2000.0
    distance_step: float = 2.0
    angle_step: float = 1.0
    max_proposals: int = 12
    separation: float = 3.0

    def __post_init__(self):
        for value in (
            self.cell,
            self.reference_speed,
            self.half_cost,
            self.distance_step,
            self.angle_step,
            self.separation,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid breach configuration")

        for value in (self.bonus, self.aim_error):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid breach configuration")

        if self.max_proposals < 1:
            raise ValueError("Invalid breach proposal limit")


DEFAULT_BREACH_CONFIG = BreachConfig()


class BreachField:
    def __init__(
        self,
        entities,
        coordinates,
        radius,
        species=None,
        indestructible=frozenset(),
        config=DEFAULT_BREACH_CONFIG,
        terrain=(),
    ):
        self.config = config
        self.pigs = ()

        entities = tuple(entities)
        pigs = tuple(item for item in entities if isinstance(item, Pig))

        if not pigs:
            return

        def bounds(entity):
            low = coordinates.to_relative(Point(entity.bbox.x, entity.bbox.bottom))
            high = coordinates.to_relative(Point(entity.bbox.right, entity.bbox.y))

            return low.x, low.y, high.x, high.y

        boxes = [(item, bounds(item)) for item in entities]
        margin = 2 * radius + 2 * config.cell

        self.left = min(box[0] for _, box in boxes) - margin
        self.bottom = min(box[1] for _, box in boxes) - margin
        self.right = max(box[2] for _, box in boxes) + margin
        self.top = max(box[3] for _, box in boxes) + margin

        shape = (
            ceil((self.top - self.bottom) / config.cell) + 1,
            ceil((self.right - self.left) / config.cell) + 1,
        )

        solid = np.zeros(shape)
        wall = np.zeros(shape, dtype=bool)
        overrides = SPECIES_RESISTANCE.get(species, {})

        for item, box in boxes:
            if not isinstance(item, Block):
                continue

            region = self._region(box)

            if item.id in indestructible:
                wall[region] = True
                continue

            resistance = properties_for(item.material).strength * overrides.get(
                item.material, 1.0
            )
            solid[region] = np.maximum(solid[region], resistance)

        for item in terrain:
            box = (*item.minimum.as_tuple(), *item.maximum.as_tuple())

            if (
                box[0] < self.right
                and box[2] > self.left
                and box[1] < self.top
                and box[3] > self.bottom
            ):
                wall[self._region(box)] = True

        width = max(1, round(2 * radius / config.cell))

        self.resistance = uniform_filter(solid, width, mode="constant")
        self.resistance[wall] = inf
        self.pigs = tuple(
            (
                item.id,
                (box[0] - radius, box[1] - radius, box[2] + radius, box[3] + radius),
            )
            for item, box in boxes
            if isinstance(item, Pig)
        )

    def _region(self, box):
        cell = self.config.cell

        return (
            slice(
                max(0, round((box[1] - self.bottom) / cell)),
                max(1, round((box[3] - self.bottom) / cell)),
            ),
            slice(
                max(0, round((box[0] - self.left) / cell)),
                max(1, round((box[2] - self.left) / cell)),
            ),
        )

    def costs(self, origins, velocities, gravity):
        origins = np.asarray(origins, dtype=float).reshape(-1, 2)
        velocities = np.asarray(velocities, dtype=float).reshape(-1, 2)
        result = np.full(len(origins), inf)

        if not self.pigs or not len(origins):
            return result

        cell = self.config.cell
        forward = velocities[:, 0] > 1e-6

        if not forward.any():
            return result

        vx = np.where(forward, velocities[:, 0], 1.0)[:, None]
        vy = velocities[:, 1:2]

        x = np.arange(self.left, self.right, cell)[None, :]
        time = (x - origins[:, :1]) / vx
        y = origins[:, 1:2] + vy * time - 0.5 * gravity * time**2
        slope = (vy - gravity * time) / vx
        speed = vx * np.hypot(1.0, slope)

        ahead = time >= 0
        inside = ahead & (y >= self.bottom) & (y < self.top)

        rows = np.clip(
            ((y - self.bottom) / cell).astype(int), 0, self.resistance.shape[0] - 1
        )
        columns = np.clip(
            np.round((x - self.left) / cell).astype(int),
            0,
            self.resistance.shape[1] - 1,
        )
        step = cell * np.minimum(np.hypot(1.0, slope), 4.0)
        material = np.where(
            inside, self.resistance[rows, np.broadcast_to(columns, rows.shape)], 0.0
        )
        crossed = np.cumsum(
            np.where(material > 0, material * step, 0.0),
            axis=1,
        )
        crossed[np.isnan(crossed)] = inf

        grounded = np.cumsum(ahead & (y < self.bottom), axis=1) > 0
        effort = (self.config.reference_speed / speed) ** 2

        for _, (left, low, right, high) in self.pigs:
            hit = ahead & ~grounded & (x >= left) & (x <= right)
            hit &= (y >= low) & (y <= high)
            reached = hit.any(axis=1) & forward
            first = hit.argmax(axis=1)
            index = np.arange(len(origins))

            result = np.where(
                reached,
                np.minimum(result, (crossed * effort)[index, first]),
                result,
            )

        return result

    def robust_costs(self, origins, velocities, gravity):
        velocities = np.asarray(velocities, dtype=float).reshape(-1, 2)
        share = np.zeros(len(velocities))
        errors = (-self.config.aim_error, 0.0, self.config.aim_error)

        for error in errors:
            c, s = cos(radians(error)), sin(radians(error))
            turned = velocities @ np.array([[c, s], [-s, c]])
            share += 1 / (
                1 + self.costs(origins, turned, gravity) / self.config.half_cost
            )

        with np.errstate(divide="ignore"):
            return self.config.half_cost * (len(errors) / share - 1)

    def cost(self, projectile):
        return float(
            self.robust_costs(
                [projectile.origin.as_tuple()],
                [projectile.velocity.as_tuple()],
                projectile.gravity,
            )[0]
        )


def breach_bonus(cost, config=DEFAULT_BREACH_CONFIG):
    if cost is None or not isfinite(cost):
        return 0.0

    return config.bonus / (1.0 + cost / config.half_cost)


def propose_breach_launches(field, launch_model, position_model, gravity, domain):
    if domain is None or not field.pigs:
        return ()

    config = field.config
    parameters = []
    origins = []
    velocities = []
    seen = set()

    def steps(lower, upper, step):
        return np.linspace(lower, upper, max(2, ceil((upper - lower) / step) + 1))

    for distance in steps(
        domain.minimum_distance, domain.maximum_distance, config.distance_step
    ):
        for angle in steps(
            domain.minimum_angle, domain.maximum_angle, config.angle_step
        ):
            theta = radians(angle)
            pullback = Point(float(distance * cos(theta)), float(distance * sin(theta)))
            origin = position_model.predict(pullback).as_tuple()
            velocity = launch_model.predict(pullback).as_tuple()
            key = tuple(round(value, 6) for value in (*origin, *velocity))

            if velocity[0] <= 0 or key in seen:
                continue

            seen.add(key)
            parameters.append((float(distance), float(angle)))
            origins.append(origin)
            velocities.append(velocity)

    costs = field.robust_costs(origins, velocities, gravity)
    selected = []

    for index in np.argsort(costs, kind="stable"):
        if not isfinite(costs[index]) or len(selected) >= config.max_proposals:
            break

        distance, angle = parameters[index]

        if any(
            abs(distance - other[0]) < config.separation
            and abs(angle - other[1]) < config.separation
            for other in selected
        ):
            continue

        selected.append((distance, angle))

    return tuple(selected)
