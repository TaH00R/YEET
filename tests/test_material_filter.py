import cv2
import numpy as np
import pytest

from yeet.vision.detectors.material_filter import (
    ComponentFilterConfig,
    MaterialFilter,
    MaterialFilterConfig,
    exclude_hud,
    filter_components,
)
from yeet.vision.detectors.materials import MaterialSegmentation


@pytest.fixture
def config():
    return ComponentFilterConfig(
        min_area=20,
        max_area_fraction=0.20,
        max_width_fraction=0.80,
        max_height_fraction=0.80,
        closing_size=1,
    )


@pytest.fixture
def material_filter(config):
    return MaterialFilter(
        MaterialFilterConfig(
            wood=config,
            stone=config,
            ice=config,
            exclude_hud=False,
        )
    )


def test_empty_foreground(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    result = filter_components(mask, config)

    assert cv2.countNonZero(result) == 0


def test_small_noise_removed(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[10:12, 10:12] = 255

    result = filter_components(mask, config)

    assert cv2.countNonZero(result) == 0


def test_valid_component_preserved(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[30:50, 40:50] = 255

    result = filter_components(mask, config)

    np.testing.assert_array_equal(result, mask)


def test_large_background_removed(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[:50] = 255
    mask[70:80, 40:50] = 255

    result = filter_components(mask, config)

    assert cv2.countNonZero(result[:50]) == 0
    assert cv2.countNonZero(result) == 100


def test_excessive_width_removed(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[50:52, :] = 255

    result = filter_components(mask, config)

    assert cv2.countNonZero(result) == 0


def test_excessive_height_removed(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[:, 50:52] = 255

    result = filter_components(mask, config)

    assert cv2.countNonZero(result) == 0


def test_thin_beam_preserved(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[20:60, 50:52] = 255

    result = filter_components(mask, config)

    assert cv2.countNonZero(result) == 80


def test_diagonal_connectivity(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[30:34, 30:34] = 255
    mask[34:38, 34:38] = 255

    result = filter_components(mask, config)

    assert cv2.countNonZero(result) == 32


def test_multiple_components(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[10:20, 10:20] = 255
    mask[60:70, 60:70] = 255
    mask[90, 90] = 255

    result = filter_components(mask, config)

    assert cv2.countNonZero(result) == 200


def test_input_not_modified(config):
    mask = np.full((100, 100), 255, dtype=np.uint8)

    original = mask.copy()

    filter_components(mask, config)

    np.testing.assert_array_equal(mask, original)


def test_output_dtype(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    result = filter_components(mask, config)

    assert result.dtype == np.uint8
    assert result.shape == mask.shape


def test_hud_exclusion():
    mask = np.full(
        (1000, 1800),
        255,
        dtype=np.uint8,
    )

    result = exclude_hud(mask)

    assert result[50, 50] == 0
    assert result[50, 1750] == 0
    assert result[950, 50] == 0
    assert result[500, 900] == 255


def test_hud_input_not_modified():
    mask = np.full((100, 100), 255, dtype=np.uint8)

    exclude_hud(mask)

    assert np.all(mask == 255)


def test_all_materials_filtered(material_filter):
    wood = np.zeros((100, 100), dtype=np.uint8)
    stone = wood.copy()
    ice = wood.copy()

    wood[20:30, 20:30] = 255
    stone[40:50, 40:50] = 255
    ice[:50] = 255

    result = material_filter.apply(
        MaterialSegmentation(
            wood=wood,
            stone=stone,
            ice=ice,
        )
    )

    assert cv2.countNonZero(result.wood) == 100
    assert cv2.countNonZero(result.stone) == 100
    assert cv2.countNonZero(result.ice) == 0


def test_closing_fills_small_hole():
    config = ComponentFilterConfig(
        min_area=20,
        closing_size=3,
    )

    detector = MaterialFilter(
        MaterialFilterConfig(
            wood=config,
            exclude_hud=False,
        )
    )

    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[40:60, 40:60] = 255
    mask[50, 50] = 0

    result = detector.filter_mask(mask, config)

    assert result[50, 50] == 255
    assert cv2.countNonZero(result) == 400


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_area": 0},
        {"max_area_fraction": 0},
        {"max_area_fraction": 1.1},
        {"max_width_fraction": -1},
        {"max_height_fraction": 2},
        {"closing_size": 0},
        {"closing_size": 2},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ComponentFilterConfig(**kwargs)


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((0, 0), dtype=np.uint8),
    ],
)
def test_invalid_mask(mask, config):
    with pytest.raises(ValueError):
        filter_components(mask, config)


def test_deterministic_filtering(material_filter, config):
    rng = np.random.default_rng(42)

    mask = (rng.random((100, 100)) > 0.5).astype(np.uint8) * 255

    first = material_filter.filter_mask(mask, config)
    second = material_filter.filter_mask(mask, config)

    np.testing.assert_array_equal(first, second)


from dataclasses import replace

from yeet.vision.detectors.material_filter import foreground_bounds


def test_empty_foreground_bounds():
    mask = np.zeros((100, 100), dtype=np.uint8)

    assert foreground_bounds(mask) is None


def test_foreground_bounds():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[20:40, 30:50] = 255

    assert foreground_bounds(mask) == (30, 20, 50, 40)


def test_padded_foreground_bounds():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[20:40, 30:50] = 255

    assert foreground_bounds(mask, 5) == (25, 15, 55, 45)


def test_foreground_bounds_clipped():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[:10, :10] = 255

    assert foreground_bounds(mask, 20) == (0, 0, 30, 30)


@pytest.mark.parametrize(
    "algorithm",
    [
        cv2.CCL_DEFAULT,
        cv2.CCL_WU,
        cv2.CCL_GRANA,
        cv2.CCL_SPAGHETTI,
    ],
)
def test_algorithm_equivalence(algorithm, config):
    rng = np.random.default_rng(42)

    mask = (rng.random((200, 200)) > 0.65).astype(np.uint8) * 255

    mask[40:60, 80:100] = 255
    mask[100:140, 140:160] = 255

    expected = filter_components(
        mask,
        config,
        algorithm=cv2.CCL_DEFAULT,
    )

    actual = filter_components(
        mask,
        config,
        algorithm=algorithm,
    )

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("closing_size", [1, 3, 5, 7])
def test_cropped_filter_equivalence(seed, closing_size):
    rng = np.random.default_rng(seed)

    mask = np.zeros((240, 320), dtype=np.uint8)

    for _ in range(20):
        x = int(rng.integers(0, 300))
        y = int(rng.integers(0, 220))

        width = int(rng.integers(3, 20))
        height = int(rng.integers(3, 20))

        mask[y : y + height, x : x + width] = 255

    config = ComponentFilterConfig(
        min_area=10,
        closing_size=closing_size,
    )

    settings = MaterialFilterConfig(
        wood=config,
        exclude_hud=False,
        crop=False,
    )

    reference = MaterialFilter(settings)

    optimized = MaterialFilter(replace(settings, crop=True))

    expected = reference.filter_mask(mask, config)
    actual = optimized.filter_mask(mask, config)

    np.testing.assert_array_equal(actual, expected)
