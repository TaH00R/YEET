import cv2
import numpy as np
import pytest

from yeet.vision.score_segmentation import (
    extract_final_score_region,
    normalize_glyph,
    score_mask,
    segment_digits,
)


def make_mask(text):
    image = np.zeros(
        (80, 400),
        dtype=np.uint8,
    )

    cv2.putText(
        image,
        text,
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        255,
        3,
        cv2.LINE_8,
    )

    return image


@pytest.mark.parametrize(
    "text",
    [
        "0",
        "1",
        "12",
        "123",
        "1234",
        "31870",
        "88888",
        "00000",
        "5133",
        "1234567890",
    ],
)
def test_digit_count(text):
    glyphs = segment_digits(make_mask(text))

    assert len(glyphs) == len(text)


def test_left_to_right_order():
    glyphs = segment_digits(make_mask("12345"))

    positions = [glyph.bbox[0] for glyph in glyphs]

    assert positions == sorted(positions)


def test_glyph_dimensions():
    glyphs = segment_digits(make_mask("123"))

    for glyph in glyphs:
        assert glyph.image.shape == (36, 24)
        assert glyph.image.dtype == np.uint8


def test_binary_normalization():
    result = normalize_glyph(make_mask("5"))

    assert set(np.unique(result)) <= {
        0,
        255,
    }


def test_padding():
    result = normalize_glyph(make_mask("8"))

    assert not result[:2].any()
    assert not result[-2:].any()
    assert not result[:, :2].any()
    assert not result[:, -2:].any()


def test_aspect_ratio_preserved():
    mask = np.full(
        (40, 5),
        255,
        dtype=np.uint8,
    )

    result = normalize_glyph(mask)

    points = cv2.findNonZero(result)

    _, _, width, height = cv2.boundingRect(points)

    assert height > width * 5


def test_empty_mask():
    mask = np.zeros(
        (80, 400),
        dtype=np.uint8,
    )

    assert segment_digits(mask) == ()


def test_noise_rejected():
    mask = make_mask("5")

    mask[2, 2] = 255
    mask[3, 300] = 255

    assert len(segment_digits(mask)) == 1


def test_wide_component_rejected():
    mask = np.zeros(
        (80, 400),
        dtype=np.uint8,
    )

    mask[10:50, 10:200] = 255

    assert segment_digits(mask) == ()


def test_gold_segmentation():
    image = np.zeros(
        (80, 100, 3),
        dtype=np.uint8,
    )

    image[20:60, 20:40] = (
        40,
        210,
        255,
    )

    mask = score_mask(image)

    assert mask[30, 30] == 255
    assert mask[0, 0] == 0


def test_score_region():
    frame = np.zeros(
        (1053, 1840, 3),
        dtype=np.uint8,
    )

    region = extract_final_score_region(frame)

    assert region.shape[0] > 0
    assert region.shape[1] > 0
    assert region.shape[0] < 100


def test_empty_glyph_rejected():
    with pytest.raises(ValueError):
        normalize_glyph(
            np.zeros(
                (20, 20),
                dtype=np.uint8,
            )
        )


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.zeros((0, 0), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
    ],
)
def test_invalid_masks(mask):
    with pytest.raises(ValueError):
        segment_digits(mask)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_area": 0},
        {"min_height": 0},
    ],
)
def test_invalid_constraints(kwargs):
    with pytest.raises(ValueError):
        segment_digits(
            make_mask("1"),
            **kwargs,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 4},
        {"height": 4},
        {"padding": -1},
    ],
)
def test_invalid_normalization(kwargs):
    with pytest.raises(ValueError):
        normalize_glyph(
            make_mask("1"),
            **kwargs,
        )
