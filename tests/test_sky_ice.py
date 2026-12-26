import numpy as np
import pytest

from yeet.vision.detectors.materials import MaterialDetector, MaterialDetectorConfig


def scene(background, width=400):
    image = np.full((60, width, 3), (100, background, 235), dtype=np.uint8)
    image[20:40, 150:220] = (100, 158, 238)

    return image


@pytest.mark.parametrize("background", [40, 75, 100, 125])
def test_ice_separates_from_sky(background):
    ice = MaterialDetector().segment_hsv(scene(background)).ice

    assert np.all(ice[20:40, 150:220] == 255)
    assert np.count_nonzero(ice) == 20 * 70


def test_sparse_sky_preserves_absolute_threshold():
    image = np.zeros((60, 400, 3), dtype=np.uint8)
    image[20:40, 150:220] = (100, 100, 238)

    assert np.count_nonzero(MaterialDetector().segment_hsv(image).ice) == 20 * 70


@pytest.mark.parametrize(
    "values",
    [{"sky_contrast": -1}, {"sky_coverage": 0}, {"minimum_sky_pixels": 0}],
)
def test_invalid_sky_configuration(values):
    with pytest.raises(ValueError):
        MaterialDetectorConfig(**values)
