from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from yeet.vision.inspection_perception import (
    InspectionPigPerception,
    InspectionSearchConfig,
    build_inspection_regions,
    tile_positions,
)


def test_tile_positions_cover_boundary():
    positions = tile_positions(0, 640, 256, 160)

    assert positions[0] == 0
    assert positions[-1] == 384


def test_tile_positions_small_image():
    assert tile_positions(0, 100, 256, 160) == (0,)


def test_empty_green_regions():
    hsv = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    assert build_inspection_regions(hsv) == ()


def test_hud_exclusion():
    hsv = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    hsv[10:50, 10:50] = (60, 200, 200)

    assert build_inspection_regions(hsv) == ()


def test_small_green_object():
    hsv = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    hsv[300:310, 400:410] = (60, 200, 200)

    regions = build_inspection_regions(hsv)

    assert regions

    assert any(
        x <= 400 and y <= 300 and x + w >= 410 and y + h >= 310
        for x, y, w, h in regions
    )


def test_connected_green_terrain():
    hsv = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    hsv[400:450, :] = (60, 200, 200)
    hsv[380:400, 300:330] = (60, 200, 200)

    regions = build_inspection_regions(hsv)

    assert any(
        x <= 300 and y <= 380 and x + w >= 330 and y + h >= 400
        for x, y, w, h in regions
    )


def test_region_budget():
    hsv = np.full(
        (1080, 1920, 3),
        (60, 200, 200),
        dtype=np.uint8,
    )

    config = InspectionSearchConfig(
        max_regions=5,
    )

    assert len(build_inspection_regions(hsv, config)) == 5


def test_invalid_overlap():
    with pytest.raises(ValueError):
        InspectionSearchConfig(
            tile_size=128,
            tile_overlap=128,
        )


def test_sprite_search_without_color_candidates():
    verifier = Mock()
    verifier.verify.return_value.pigs = ()
    verifier.verify.return_value.rejected = ()

    sprite_detector = Mock()
    sprite_detector.detect_regions.return_value = ()

    perception = InspectionPigPerception(
        verifier,
        sprite_detector,
    )

    hsv = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    hsv[300:310, 400:410] = (60, 200, 200)

    image = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR,
    )

    perception.detect(image)

    sprite_detector.detect_regions.assert_called_once()

    assert perception.last_stats.search_regions > 0


def test_invalid_image():
    perception = InspectionPigPerception(Mock())

    with pytest.raises(ValueError):
        perception.detect(np.zeros((100, 100), dtype=np.uint8))
