from dataclasses import replace
from random import Random

import cv2
import numpy as np
import pytest

from yeet.vision.terrain import (
    DEFAULT_CONFIG,
    HSVRange,
    TerrainSegmentationConfig,
    TerrainSegmenter,
    clean_mask,
    segment_colors,
)
from yeet.world.geometry import Point

SKY = (140, 200, 240)
GROUND = (145, 100, 55)
GRASS = (85, 150, 50)


def scene(width=320, height=200):
    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    image[:, :] = SKY

    return image


def exact_config(**kwargs):
    config = TerrainSegmentationConfig(
        opening_size=0,
        closing_size=0,
    )

    return replace(config, **kwargs)


def test_empty_sky():
    result = TerrainSegmenter().reconstruct(scene())

    assert result.accepted_components == 0
    assert result.terrain.occupied_pixels == 0


def test_flat_ground():
    image = scene()
    image[150:, :] = GROUND

    result = TerrainSegmenter(exact_config()).reconstruct(image)

    assert result.accepted_components == 1
    assert result.terrain.ground_profile == (150,) * 320
    assert result.terrain.occupied_pixels == 16000


def test_ground_and_grass_connected():
    image = scene()

    image[150:, :] = GROUND
    image[145:150, :] = GRASS

    result = TerrainSegmenter(exact_config()).reconstruct(image)

    assert result.accepted_components == 1
    assert result.terrain.ground_height(100) == 145


def test_hill_reconstruction():
    image = scene()

    points = np.array(
        [
            [0, 150],
            [80, 150],
            [140, 80],
            [180, 80],
            [240, 150],
            [319, 150],
            [319, 199],
            [0, 199],
        ],
        dtype=np.int32,
    )

    cv2.fillPoly(
        image,
        [points],
        GROUND,
    )

    result = TerrainSegmenter(exact_config()).reconstruct(image)

    terrain = result.terrain

    assert terrain.ground_height(20) == 150
    assert terrain.ground_height(160) == 80
    assert terrain.ground_height(300) == 150


def test_disconnected_region_rejected():
    image = scene()

    image[150:, :] = GROUND
    image[40:70, 100:160] = GROUND

    result = TerrainSegmenter(exact_config()).reconstruct(image)

    assert result.accepted_components == 1
    assert result.rejected_components == 1

    assert result.terrain.occupied(Point(120, 50)) is False


def test_platform_enabled():
    image = scene()

    image[150:, :] = GROUND
    image[40:70, 100:160] = GROUND

    result = TerrainSegmenter(exact_config(include_platforms=True)).reconstruct(image)

    assert result.accepted_components == 2

    assert result.terrain.occupied(Point(120, 50)) is True

    assert result.terrain.ground_height(120) == 150


def test_platform_size_gate():
    image = scene()

    image[150:, :] = GROUND
    image[40:45, 100:110] = GROUND

    result = TerrainSegmenter(exact_config(include_platforms=True)).reconstruct(image)

    assert result.accepted_components == 1


def test_ground_connected_flag():
    image = scene()

    image[150:, :] = GROUND
    image[40:70, 100:160] = GROUND

    result = TerrainSegmenter(exact_config(include_platforms=True)).reconstruct(image)

    assert sum(region.ground_connected for region in result.terrain.regions) == 1


def test_exclusion_mask():
    image = scene()
    image[150:, :] = GROUND

    exclusion = np.zeros(
        image.shape[:2],
        dtype=np.uint8,
    )

    exclusion[155:165, 100:120] = 1

    result = TerrainSegmenter(exact_config()).reconstruct(
        image,
        exclusion_mask=exclusion,
    )

    assert result.terrain.occupied(Point(110, 160)) is False

    assert result.terrain.occupied(Point(90, 160)) is True


def test_exclusion_survives_morphology():
    image = scene()
    image[150:, :] = GROUND

    exclusion = np.zeros(
        image.shape[:2],
        dtype=np.uint8,
    )

    exclusion[170, 100] = 1

    result = TerrainSegmenter().reconstruct(
        image,
        exclusion_mask=exclusion,
    )

    assert result.terrain.occupied(Point(100, 170)) is False


def test_opening_removes_noise():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[30:70, 30:70] = 255
    mask[10, 10] = 255

    cleaned = clean_mask(
        mask,
        replace(
            DEFAULT_CONFIG,
            closing_size=0,
        ),
    )

    assert cleaned[10, 10] == 0
    assert cleaned[50, 50] == 255


def test_closing_fills_small_hole():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[30:70, 30:70] = 255
    mask[50, 50] = 0

    cleaned = clean_mask(
        mask,
        replace(
            DEFAULT_CONFIG,
            opening_size=0,
        ),
    )

    assert cleaned[50, 50] == 255


def test_contour_coordinates():
    image = scene()
    image[150:, 80:180] = GROUND

    result = TerrainSegmenter(exact_config()).reconstruct(image)

    region = result.terrain.regions[0]

    assert len(region.contour) >= 4

    assert min(point.x for point in region.contour) == 80

    assert min(point.y for point in region.contour) == 150


def test_rgb_color_segmentation():
    image = scene()
    image[150:, :] = GROUND

    mask = segment_colors(
        image,
        DEFAULT_CONFIG.color_ranges,
    )

    assert mask[170, 100] == 255
    assert mask[100, 100] == 0


@pytest.mark.parametrize("seed", range(20))
def test_randomized_flat_ground(seed):
    rng = Random(seed)

    ground_y = rng.randint(80, 180)

    image = scene()
    image[ground_y:, :] = GROUND

    result = TerrainSegmenter(exact_config()).reconstruct(image)

    assert result.terrain.ground_profile == (ground_y,) * 320


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_component_area": 0},
        {"opening_size": 2},
        {"closing_size": -1},
        {"bottom_anchor_rows": 0},
        {"min_platform_area": 0},
        {"min_platform_width": 0},
        {"contour_epsilon": -1},
        {"color_ranges": ()},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        TerrainSegmentationConfig(**kwargs)


def test_invalid_hsv_range():
    with pytest.raises(ValueError):
        HSVRange(
            lower=(0, 0, 0),
            upper=(180, 255, 255),
        )


def test_invalid_image_shape():
    with pytest.raises(ValueError):
        TerrainSegmenter().reconstruct(np.zeros((100, 100), dtype=np.uint8))


def test_invalid_image_dtype():
    with pytest.raises(TypeError):
        TerrainSegmenter().reconstruct(np.zeros((100, 100, 3), dtype=np.float32))


def test_invalid_exclusion_shape():
    with pytest.raises(ValueError):
        TerrainSegmenter().reconstruct(
            scene(),
            exclusion_mask=np.zeros(
                (10, 10),
                dtype=np.uint8,
            ),
        )
