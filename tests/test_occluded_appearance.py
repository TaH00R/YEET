import numpy as np

from yeet.vision.detectors.occluded_appearance import (
    OcclusionConfig,
    connected_wood_visibility,
    masked_score_map,
)


def test_masked_recognition_ignores_occlusion():
    template = np.full(
        (20, 20, 3),
        (20, 30, 220),
        dtype=np.uint8,
    )

    image = template.copy()

    image[:, :6] = (40, 80, 120)

    alpha = np.full(
        (20, 20),
        255,
        dtype=np.uint8,
    )

    visibility = np.ones(
        (20, 20),
        dtype=np.float32,
    )

    visibility[:, :6] = 0

    scores, coverage = masked_score_map(
        image,
        template,
        alpha,
        visibility,
        OcclusionConfig(),
    )

    assert scores[0, 0] > 0.98
    assert np.isclose(coverage[0, 0], 0.70)


def test_insufficient_visibility_is_rejected():
    image = np.zeros(
        (20, 20, 3),
        dtype=np.uint8,
    )

    alpha = np.full(
        (20, 20),
        255,
        dtype=np.uint8,
    )

    visibility = np.zeros(
        (20, 20),
        dtype=np.float32,
    )

    visibility[:, :4] = 1

    scores, _ = masked_score_map(
        image,
        image,
        alpha,
        visibility,
        OcclusionConfig(),
    )

    assert scores[0, 0] == -1.0


def test_empty_occlusion_mask_is_rejected():
    image = np.zeros(
        (20, 20, 3),
        dtype=np.uint8,
    )

    alpha = np.full(
        (20, 20),
        255,
        dtype=np.uint8,
    )

    visibility = np.ones(
        (20, 20),
        dtype=np.float32,
    )

    scores, _ = masked_score_map(
        image,
        image,
        alpha,
        visibility,
        OcclusionConfig(),
    )

    assert scores[0, 0] == -1.0


def test_connected_wood_mask():
    image = np.full(
        (40, 40, 3),
        (220, 200, 140),
        dtype=np.uint8,
    )

    image[5:, 8:13] = (
        30,
        90,
        150,
    )

    image[5:10, 25:30] = (
        30,
        90,
        150,
    )

    visible = connected_wood_visibility(image)

    assert np.all(visible[5:, 8:13] == 0)
    assert np.all(visible[5:10, 25:30] == 1)


def test_visible_mismatches_remain_penalized():
    image = np.zeros(
        (20, 20, 3),
        dtype=np.uint8,
    )

    template = np.full_like(
        image,
        255,
    )

    alpha = np.full(
        (20, 20),
        255,
        dtype=np.uint8,
    )

    visibility = np.ones(
        (20, 20),
        dtype=np.float32,
    )

    visibility[:, :6] = 0

    scores, _ = masked_score_map(
        image,
        template,
        alpha,
        visibility,
        OcclusionConfig(),
    )

    assert scores[0, 0] < 0.05
