from random import Random

import numpy as np
import pytest

from yeet.world.geometry import Point
from yeet.world.terrain import (
    TerrainCollisionStatus,
    TerrainMap,
)


def flat_ground():
    mask = np.zeros(
        (100, 200),
        dtype=np.uint8,
    )

    mask[80:, :] = 1

    return TerrainMap(mask)


def test_empty_map():
    terrain = TerrainMap(np.zeros((100, 200), dtype=np.uint8))

    assert terrain.width == 200
    assert terrain.height == 100
    assert terrain.occupied_pixels == 0
    assert terrain.coverage == 0.0


def test_ground_profile():
    terrain = flat_ground()

    assert terrain.ground_profile == (80,) * 200
    assert terrain.ground_height(50) == 80


def test_missing_ground():
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[80:, :100] = 1

    terrain = TerrainMap(mask)

    assert terrain.ground_height(50) == 80
    assert terrain.ground_height(150) is None


@pytest.mark.parametrize("x", [-10, -1, 200, 1000])
def test_ground_outside_map(x):
    assert flat_ground().ground_height(x) is None


def test_occupancy():
    terrain = flat_ground()

    assert terrain.occupied(Point(50, 90)) is True
    assert terrain.occupied(Point(50, 70)) is False
    assert terrain.occupied(Point(-1, 50)) is None


def test_mask_is_immutable():
    terrain = flat_ground()

    with pytest.raises(ValueError):
        terrain.mask[0, 0] = 1


def test_mask_is_copied():
    mask = np.zeros((100, 200), dtype=np.uint8)

    terrain = TerrainMap(mask)

    mask[:, :] = 1

    assert terrain.occupied_pixels == 0


def test_clear_segment():
    result = flat_ground().segment_collision(
        Point(10, 20),
        Point(180, 40),
    )

    assert result.clear
    assert not result.blocked


def test_ground_collision():
    result = flat_ground().segment_collision(
        Point(50, 20),
        Point(50, 90),
    )

    assert result.blocked
    assert result.position.y == pytest.approx(80)
    assert result.fraction == pytest.approx(60 / 70)


@pytest.mark.parametrize("radius", [0, 1, 2, 5, 10, 15])
def test_radius_collision(radius):
    result = flat_ground().segment_collision(
        Point(50, 20),
        Point(50, 95),
        radius=radius,
    )

    assert result.blocked

    assert result.position.y == pytest.approx(80 - radius)


def test_radius_grazing_collision():
    terrain = flat_ground()

    assert terrain.segment_collision(
        Point(20, 75),
        Point(180, 75),
        radius=5,
    ).blocked

    assert terrain.segment_collision(
        Point(20, 75),
        Point(180, 75),
        radius=4,
    ).clear


def test_thin_obstacle_tunneling():
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[:, 100] = 1

    terrain = TerrainMap(mask)

    result = terrain.segment_collision(
        Point(10, 50),
        Point(190, 50),
    )

    assert result.blocked
    assert result.position.x == pytest.approx(100)


def test_reverse_direction():
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[:, 100] = 1

    terrain = TerrainMap(mask)

    result = terrain.segment_collision(
        Point(190, 50),
        Point(10, 50),
    )

    assert result.blocked
    assert result.position.x == pytest.approx(101)


def test_stationary_point_collision():
    result = flat_ground().segment_collision(
        Point(50, 90),
        Point(50, 90),
    )

    assert result.blocked
    assert result.fraction == 0.0


def test_stationary_point_clear():
    result = flat_ground().segment_collision(
        Point(50, 20),
        Point(50, 20),
    )

    assert result.clear


def test_trajectory_first_collision():
    result = flat_ground().trajectory_collision(
        [
            Point(20, 20),
            Point(40, 10),
            Point(60, 50),
            Point(80, 90),
        ]
    )

    assert result.blocked
    assert result.segment_index == 2
    assert result.position.y == pytest.approx(80)


def test_clear_trajectory():
    result = flat_ground().trajectory_collision(
        [
            Point(20, 40),
            Point(60, 20),
            Point(100, 50),
        ]
    )

    assert result.clear


def test_single_point_trajectory():
    result = flat_ground().trajectory_collision(
        [
            Point(50, 90),
        ]
    )

    assert result.blocked
    assert result.segment_index == 0


def test_empty_trajectory():
    with pytest.raises(ValueError):
        flat_ground().trajectory_collision([])


def test_outside_frame_unknown():
    result = flat_ground().segment_collision(
        Point(50, 20),
        Point(250, 20),
    )

    assert result.status == TerrainCollisionStatus.UNKNOWN
    assert not result.clear


def test_known_collision_outside_frame():
    result = flat_ground().segment_collision(
        Point(50, 20),
        Point(50, 150),
    )

    assert result.blocked


def test_radius_outside_frame_unknown():
    result = flat_ground().segment_collision(
        Point(2, 20),
        Point(50, 20),
        radius=5,
    )

    assert result.status == TerrainCollisionStatus.UNKNOWN


def test_floating_platform_not_ground_profile():
    ground = np.zeros((100, 200), dtype=np.uint8)
    ground[80:, :] = 1

    mask = ground.copy()
    mask[40:45, 50:150] = 1

    terrain = TerrainMap(
        mask,
        ground_mask=ground,
    )

    assert terrain.ground_height(100) == 80

    assert terrain.segment_collision(
        Point(100, 10),
        Point(100, 60),
    ).blocked


def test_clear_below_floating_platform():
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[40:45, 50:150] = 1

    terrain = TerrainMap(mask)

    assert terrain.segment_collision(
        Point(20, 60),
        Point(180, 60),
    ).clear


@pytest.mark.parametrize(
    "radius",
    [-1, float("nan"), float("inf")],
)
def test_invalid_radius(radius):
    with pytest.raises(ValueError):
        flat_ground().segment_collision(
            Point(10, 10),
            Point(20, 20),
            radius,
        )


@pytest.mark.parametrize("seed", range(20))
def test_randomized_vertical_collisions(seed):
    rng = Random(seed)

    ground_y = rng.randint(40, 80)
    radius = rng.randint(0, 10)

    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[ground_y:, :] = 1

    terrain = TerrainMap(mask)

    x = rng.randint(20, 180)

    result = terrain.segment_collision(
        Point(x, 20),
        Point(x, 90),
        radius,
    )

    assert result.blocked

    assert result.position.y == pytest.approx(ground_y - radius)


@pytest.mark.parametrize("seed", range(20))
def test_randomized_horizontal_collisions(seed):
    rng = Random(seed)

    obstacle_x = rng.randint(40, 160)
    radius = rng.randint(0, 10)

    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[:, obstacle_x] = 1

    terrain = TerrainMap(mask)

    result = terrain.segment_collision(
        Point(20, 50),
        Point(180, 50),
        radius,
    )

    assert result.blocked

    assert result.position.x == pytest.approx(obstacle_x - radius)


def test_invalid_ground_shape():
    with pytest.raises(ValueError):
        TerrainMap(
            np.zeros((100, 200), dtype=np.uint8),
            np.zeros((50, 100), dtype=np.uint8),
        )


def test_ground_outside_occupancy():
    with pytest.raises(ValueError):
        TerrainMap(
            np.zeros((100, 200), dtype=np.uint8),
            np.ones((100, 200), dtype=np.uint8),
        )
