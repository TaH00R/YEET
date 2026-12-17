from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import ceil, floor, isfinite

import numpy as np

from yeet.world.geometry import Point


class TerrainCollisionStatus(StrEnum):
    CLEAR = "clear"
    COLLISION = "collision"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class TerrainRegion:
    id: int
    area: int
    ground_connected: bool
    contour: tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class TerrainCollision:
    status: TerrainCollisionStatus
    segment_index: int | None = None
    fraction: float | None = None
    position: Point | None = None

    @property
    def blocked(self) -> bool:
        return self.status == TerrainCollisionStatus.COLLISION

    @property
    def clear(self) -> bool:
        return self.status == TerrainCollisionStatus.CLEAR


def validate_radius(radius: float) -> None:
    if not isfinite(radius) or radius < 0.0:
        raise ValueError("Invalid collision radius")


def validate_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray):
        raise TypeError("Expected numpy array")

    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Invalid terrain mask")

    if mask.dtype.kind not in "bui":
        raise TypeError("Invalid mask dtype")


class TerrainMap:
    def __init__(
        self,
        mask: np.ndarray,
        ground_mask: np.ndarray | None = None,
        regions: Sequence[TerrainRegion] = (),
    ) -> None:
        validate_mask(mask)

        occupancy = np.asarray(mask != 0, dtype=np.uint8)

        if ground_mask is None:
            ground = occupancy
        else:
            validate_mask(ground_mask)

            if ground_mask.shape != occupancy.shape:
                raise ValueError("Ground mask shape mismatch")

            ground = np.asarray(
                ground_mask != 0,
                dtype=np.uint8,
            )

            if np.any(ground > occupancy):
                raise ValueError("Ground must be part of terrain")

        self._height, self._width = occupancy.shape

        self._mask = np.frombuffer(
            occupancy.tobytes(),
            dtype=np.uint8,
        ).reshape(occupancy.shape)

        self._ground_mask = np.frombuffer(
            ground.tobytes(),
            dtype=np.uint8,
        ).reshape(ground.shape)

        self._regions = tuple(regions)

        valid = np.any(
            self._ground_mask,
            axis=0,
        )

        first = np.argmax(
            self._ground_mask,
            axis=0,
        )

        self._profile = tuple(
            int(first[x]) if valid[x] else None for x in range(self._width)
        )

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def mask(self) -> np.ndarray:
        return self._mask

    @property
    def ground_mask(self) -> np.ndarray:
        return self._ground_mask

    @property
    def regions(self) -> tuple[TerrainRegion, ...]:
        return self._regions

    @property
    def ground_profile(self) -> tuple[int | None, ...]:
        return self._profile

    @property
    def occupied_pixels(self) -> int:
        return int(np.count_nonzero(self._mask))

    @property
    def coverage(self) -> float:
        return self.occupied_pixels / (self.width * self.height)

    def ground_height(self, x: int) -> int | None:
        if type(x) is not int:
            raise TypeError("Invalid column type")

        if not 0 <= x < self.width:
            return None

        return self._profile[x]

    def contains(self, point: Point) -> bool:
        return 0.0 <= point.x < self.width and 0.0 <= point.y < self.height

    def fully_observable(
        self,
        point: Point,
        radius: float = 0.0,
    ) -> bool:
        validate_radius(radius)

        return (
            radius <= point.x < self.width - radius
            and radius <= point.y < self.height - radius
        )

    def occupied(self, point: Point) -> bool | None:
        if not self.contains(point):
            return None

        return bool(
            self._mask[
                floor(point.y),
                floor(point.x),
            ]
        )

    def segment_collision(
        self,
        start: Point,
        end: Point,
        radius: float = 0.0,
    ) -> TerrainCollision:
        validate_radius(radius)

        x0 = max(
            0,
            floor(min(start.x, end.x) - radius) - 1,
        )

        x1 = min(
            self.width,
            ceil(max(start.x, end.x) + radius) + 1,
        )

        y0 = max(
            0,
            floor(min(start.y, end.y) - radius) - 1,
        )

        y1 = min(
            self.height,
            ceil(max(start.y, end.y) + radius) + 1,
        )

        observable = self.fully_observable(start, radius) and self.fully_observable(
            end, radius
        )

        fallback = TerrainCollision(
            TerrainCollisionStatus.CLEAR
            if observable
            else TerrainCollisionStatus.UNKNOWN
        )

        if x0 >= x1 or y0 >= y1:
            return fallback

        ys, xs = np.nonzero(self._mask[y0:y1, x0:x1])

        if xs.size == 0:
            return fallback

        xs = xs.astype(np.float64) + x0
        ys = ys.astype(np.float64) + y0

        left = xs - radius
        right = xs + 1.0 + radius

        top = ys - radius
        bottom = ys + 1.0 + radius

        dx = end.x - start.x
        dy = end.y - start.y

        enter = np.zeros(
            xs.size,
            dtype=np.float64,
        )

        leave = np.ones(
            xs.size,
            dtype=np.float64,
        )

        valid = np.ones(
            xs.size,
            dtype=np.bool_,
        )

        for origin, direction, low, high in (
            (start.x, dx, left, right),
            (start.y, dy, top, bottom),
        ):
            if direction == 0.0:
                valid &= (origin >= low) & (origin <= high)
                continue

            first = (low - origin) / direction
            second = (high - origin) / direction

            enter = np.maximum(
                enter,
                np.minimum(first, second),
            )

            leave = np.minimum(
                leave,
                np.maximum(first, second),
            )

        valid &= enter <= leave

        if not np.any(valid):
            return fallback

        fraction = float(np.min(enter[valid]))

        return TerrainCollision(
            status=TerrainCollisionStatus.COLLISION,
            fraction=fraction,
            position=Point(
                start.x + dx * fraction,
                start.y + dy * fraction,
            ),
        )

    def trajectory_collision(
        self,
        points: Sequence[Point],
        radius: float = 0.0,
    ) -> TerrainCollision:
        validate_radius(radius)

        if not points:
            raise ValueError("Empty trajectory")

        if len(points) == 1:
            result = self.segment_collision(
                points[0],
                points[0],
                radius,
            )

            return TerrainCollision(
                status=result.status,
                segment_index=0 if result.blocked else None,
                fraction=result.fraction,
                position=result.position,
            )

        unknown = False

        for index in range(len(points) - 1):
            result = self.segment_collision(
                points[index],
                points[index + 1],
                radius,
            )

            if result.blocked:
                return TerrainCollision(
                    status=result.status,
                    segment_index=index,
                    fraction=result.fraction,
                    position=result.position,
                )

            unknown |= result.status == TerrainCollisionStatus.UNKNOWN

        return TerrainCollision(
            TerrainCollisionStatus.UNKNOWN if unknown else TerrainCollisionStatus.CLEAR
        )
