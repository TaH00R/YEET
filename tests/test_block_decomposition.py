import numpy as np
import pytest

from yeet.vision.detectors.block_decomposition import (
    BlockDecomposer,
    DecompositionConfig,
    RectangleRegion,
    largest_rectangle,
)


@pytest.fixture
def config():
    return DecompositionConfig(
        min_area=16,
        min_side=2,
        max_aspect_ratio=50,
        min_remaining_fraction=0,
    )


@pytest.fixture
def decomposer(config):
    return BlockDecomposer(config)


@pytest.fixture
def mask():
    return np.zeros((120, 160), dtype=np.uint8)


def test_empty_mask(decomposer, mask):
    result = decomposer.decompose(mask)

    assert result.rectangles == ()
    assert result.original_pixels == 0
    assert result.coverage == 0


def test_rectangle_properties():
    region = RectangleRegion(10, 20, 30, 10)

    assert region.area == 300
    assert region.center == (24.5, 24.5)
    assert region.aspect_ratio == 3
    assert region.bbox == (10, 20, 30, 10)


def test_single_rectangle(decomposer, mask):
    mask[20:40, 30:70] = 255

    result = decomposer.decompose(mask)

    assert result.rectangles == (RectangleRegion(30, 20, 40, 20),)

    assert result.coverage == 1
    assert result.remaining_pixels == 0


def test_horizontal_beam(decomposer, mask):
    mask[20:25, 30:130] = 255

    result = decomposer.decompose(mask)

    assert len(result.rectangles) == 1
    assert result.rectangles[0].area == 500


def test_vertical_beam(decomposer, mask):
    mask[10:110, 30:35] = 255

    result = decomposer.decompose(mask)

    assert len(result.rectangles) == 1
    assert result.rectangles[0].area == 500


def test_disconnected_rectangles(decomposer, mask):
    mask[10:30, 20:60] = 255
    mask[60:100, 80:100] = 255

    result = decomposer.decompose(mask)

    assert len(result.rectangles) == 2
    assert result.coverage == 1


def test_l_shape(decomposer, mask):
    mask[20:80, 30:40] = 255
    mask[70:80, 40:100] = 255

    result = decomposer.decompose(mask)

    assert len(result.rectangles) == 2
    assert result.coverage == 1
    assert result.explained_pixels == 1200


def test_hollow_structure(decomposer, mask):
    mask[20:100, 30:110] = 255
    mask[30:90, 40:100] = 0

    result = decomposer.decompose(mask)

    assert len(result.rectangles) == 4
    assert result.coverage == 1


def test_t_shape(decomposer, mask):
    mask[20:30, 30:110] = 255
    mask[30:90, 60:70] = 255

    result = decomposer.decompose(mask)

    assert len(result.rectangles) == 2
    assert result.coverage == 1


def test_noise_rejected(decomposer, mask):
    mask[20, 30] = 255
    mask[50, 60] = 255

    result = decomposer.decompose(mask)

    assert result.rectangles == ()
    assert result.remaining_pixels == 2


def test_offset_coordinates(decomposer, mask):
    mask[20:40, 30:70] = 255

    result = decomposer.decompose(
        mask,
        offset=(1000, 500),
    )

    assert result.rectangles[0].bbox == (1030, 520, 40, 20)


def test_input_unchanged(decomposer, mask):
    mask[20:40, 30:70] = 255

    original = mask.copy()

    decomposer.decompose(mask)

    np.testing.assert_array_equal(mask, original)


def test_rectangle_limit(mask):
    mask[10:30, 20:40] = 255
    mask[60:80, 80:100] = 255

    decomposer = BlockDecomposer(DecompositionConfig(max_rectangles=1))

    result = decomposer.decompose(mask)

    assert len(result.rectangles) == 1
    assert result.coverage == 0.5
    assert result.remaining_pixels == 400


def test_roi_limit(mask):
    mask[20:40, 30:70] = 255

    decomposer = BlockDecomposer(DecompositionConfig(max_roi_pixels=100))

    result = decomposer.decompose(mask)

    assert result.rectangles == ()
    assert result.remaining_pixels == 800


def test_thin_line_rejected(decomposer, mask):
    mask[20:100, 30] = 255

    result = decomposer.decompose(mask)

    assert result.rectangles == ()
    assert result.remaining_pixels == 80


def test_largest_rectangle(config, mask):
    mask[10:20, 10:30] = 255
    mask[50:80, 60:100] = 255

    result = largest_rectangle(mask, config)

    assert result == RectangleRegion(60, 50, 40, 30)


@pytest.mark.parametrize("seed", range(20))
def test_pixel_conservation(decomposer, seed):
    rng = np.random.default_rng(seed)

    mask = np.zeros((80, 100), dtype=np.uint8)

    for _ in range(10):
        x = rng.integers(0, 80)
        y = rng.integers(0, 60)

        mask[y : y + 15, x : x + 15] = 255

    result = decomposer.decompose(mask)

    reconstructed = result.residual.copy()

    for region in result.rectangles:
        target = reconstructed[
            region.y : region.y + region.height,
            region.x : region.x + region.width,
        ]

        assert not np.any(target)

        target[:] = 255

    np.testing.assert_array_equal(
        reconstructed,
        mask,
    )

    assert result.explained_pixels + result.remaining_pixels == result.original_pixels


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_area": 0},
        {"min_side": 0},
        {"max_aspect_ratio": 0.5},
        {"max_rectangles": 0},
        {"min_remaining_fraction": -1},
        {"min_remaining_fraction": 1},
        {"max_roi_pixels": 0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        DecompositionConfig(**kwargs)
