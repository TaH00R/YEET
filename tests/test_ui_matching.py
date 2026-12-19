import cv2
import numpy as np
import pytest

from yeet.vision.ui_matching import (
    match_ui_template,
    template_variants,
)


@pytest.fixture
def template():
    rng = np.random.default_rng(42)

    return rng.integers(
        0,
        256,
        size=(40, 100),
        dtype=np.uint8,
    )


def test_reference_resolution(template):
    variants = template_variants(
        template,
        (1053, 1840),
        (1840, 1053),
    )

    assert len(variants) == 1
    assert variants[0] is template


def test_missing_reference(template):
    variants = template_variants(
        template,
        (1080, 1920),
        None,
    )

    assert len(variants) == 1


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (1840, 1053),
        (1920, 1080),
        (2560, 1440),
        (1280, 720),
    ],
)
def test_resolution_independent_matching(
    template,
    width,
    height,
):
    sx = width / 1840
    sy = height / 1053

    w = round(template.shape[1] * sx)
    h = round(template.shape[0] * sy)

    scaled = cv2.resize(
        template,
        (w, h),
        interpolation=(
            cv2.INTER_AREA
            if w <= template.shape[1] and h <= template.shape[0]
            else cv2.INTER_LINEAR
        ),
    )

    region = np.zeros(
        (200, 400),
        dtype=np.uint8,
    )

    region[20 : 20 + h, 50 : 50 + w] = scaled

    result = match_ui_template(
        region,
        template,
        (height, width),
        (1840, 1053),
    )

    assert result is not None

    confidence, location, size = result

    assert confidence > 0.99
    assert location == (50, 20)
    assert size == (w, h)


def test_template_exceeds_region(template):
    result = match_ui_template(
        np.zeros((5, 5), dtype=np.uint8),
        template,
        (1080, 1920),
        None,
    )

    assert result is None


def test_blank_region(template):
    result = match_ui_template(
        np.zeros((200, 400), dtype=np.uint8),
        template,
        (1080, 1920),
        (1840, 1053),
    )

    assert result is not None
    assert result[0] < 0.85
