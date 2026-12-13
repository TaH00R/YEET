from math import pi

import cv2
import numpy as np
import pytest

from yeet.vision.components import connected_components
from yeet.vision.features import (
    component_mask,
    extract_all_features,
    extract_features,
    mask_centroid,
)


def test_square_features():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[20:61, 20:61] = 255

    result = connected_components(mask)

    features = extract_features(
        result,
        result.components[0],
    )

    assert features.area == 1681
    assert features.contour_area == 1600.0
    assert features.perimeter == 160.0
    assert features.circularity == pytest.approx(pi / 4)
    assert features.solidity == 1.0


def test_circle_features():
    mask = np.zeros((150, 150), dtype=np.uint8)

    cv2.circle(mask, (75, 75), 40, 255, -1)

    result = connected_components(mask)

    features = extract_features(
        result,
        result.components[0],
    )

    assert features.circularity > 0.8
    assert features.solidity > 0.95

    assert features.center == (75.0, 75.0)


def test_elongated_shape():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[20:25, 10:90] = 255

    result = connected_components(mask)

    features = extract_features(
        result,
        result.components[0],
    )

    assert features.aspect_ratio == 16.0
    assert features.circularity < 0.3


def test_single_pixel():
    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[4, 5] = 255

    result = connected_components(mask)

    features = extract_features(
        result,
        result.components[0],
    )

    assert features.area == 1
    assert features.contour_area == 0.0
    assert features.circularity == 0.0
    assert features.solidity == 0.0


def test_component_roi():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[40:50, 60:75] = 255

    result = connected_components(mask)

    roi = component_mask(
        result,
        result.components[0],
    )

    assert roi.shape == (10, 15)
    assert np.all(roi == 255)


def test_area_filter():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[5, 5] = 255
    mask[20:30, 20:30] = 255
    mask[50:90, 50:90] = 255

    result = connected_components(mask)

    features = extract_all_features(
        result,
        min_area=50,
        max_area=500,
    )

    assert len(features) == 1
    assert features[0].area == 100


def test_mask_centroid():
    mask = np.zeros((20, 20), dtype=np.uint8)

    mask[4:8, 5:13] = 255

    assert mask_centroid(mask) == (8.5, 5.5)


def test_empty_centroid():
    mask = np.zeros((20, 20), dtype=np.uint8)

    assert mask_centroid(mask) is None
