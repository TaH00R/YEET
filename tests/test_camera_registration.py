import cv2
import numpy as np
import pytest

from yeet.control.coordinates import Point
from yeet.vision.camera_registration import (
    CameraRegistrar,
    CameraTransform,
)


def make_transform(
    scale=2.0,
    x=100.0,
    y=50.0,
):
    return CameraTransform(
        scale=scale,
        translation_x=x,
        translation_y=y,
        inliers=100,
        inlier_ratio=0.90,
        median_error=0.5,
    )


def test_forward_transform():
    transform = make_transform()

    assert transform.forward(
        Point(20, 30),
    ) == Point(140, 110)


def test_inverse_transform():
    transform = make_transform()

    assert transform.inverse(
        Point(140, 110),
    ) == Point(20, 30)


@pytest.mark.parametrize(
    "scale",
    [0.5, 1.0, 1.5, 2.0, 3.0],
)
def test_coordinate_roundtrip(scale):
    transform = make_transform(scale=scale)

    point = Point(123.5, 456.25)

    recovered = transform.inverse(
        transform.forward(point),
    )

    assert recovered.x == pytest.approx(point.x)
    assert recovered.y == pytest.approx(point.y)


def test_inverse_bbox():
    transform = make_transform()

    assert transform.inverse_bbox(
        (140, 110, 40, 60),
    ) == (20, 30, 20, 30)


def test_identity():
    transform = make_transform(
        scale=1.0,
        x=0.0,
        y=0.0,
    )

    assert transform.is_identity()


def test_zoom_is_not_identity():
    assert not make_transform().is_identity()


def test_translation_is_not_identity():
    transform = make_transform(
        scale=1.0,
        x=50.0,
        y=0.0,
    )

    assert not transform.is_identity()


@pytest.mark.parametrize(
    "scale",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_scale(scale):
    with pytest.raises(ValueError):
        make_transform(scale=scale)


def test_blank_frame_rejected():
    image = np.zeros(
        (300, 400, 3),
        dtype=np.uint8,
    )

    registrar = CameraRegistrar()

    assert registrar.register(image, image) is None


def test_mismatched_dimensions():
    registrar = CameraRegistrar()

    with pytest.raises(ValueError):
        registrar.register(
            np.zeros((300, 400, 3), dtype=np.uint8),
            np.zeros((200, 400, 3), dtype=np.uint8),
        )


def textured_image():
    rng = np.random.default_rng(42)

    image = np.full(
        (480, 640, 3),
        170,
        dtype=np.uint8,
    )

    for _ in range(250):
        x = int(rng.integers(30, 610))
        y = int(rng.integers(70, 410))
        radius = int(rng.integers(3, 12))

        color = tuple(int(value) for value in rng.integers(0, 255, 3))

        cv2.circle(
            image,
            (x, y),
            radius,
            color,
            -1,
        )

    return image


def test_register_identity():
    image = textured_image()

    transform = CameraRegistrar().register(
        image,
        image,
    )

    assert transform is not None
    assert transform.is_identity()


def test_register_zoom():
    image = textured_image()

    matrix = np.float32(
        [
            [1.25, 0, -60],
            [0, 1.25, -40],
        ]
    )

    zoomed = cv2.warpAffine(
        image,
        matrix,
        (640, 480),
    )

    transform = CameraRegistrar().register(
        image,
        zoomed,
    )

    assert transform is not None
    assert transform.scale == pytest.approx(
        1.25,
        abs=0.02,
    )

    assert transform.translation_x == pytest.approx(
        -60,
        abs=3,
    )

    assert transform.translation_y == pytest.approx(
        -40,
        abs=3,
    )


def layered_scene():
    rng = np.random.default_rng(123)

    background = np.full(
        (480, 640, 3),
        (210, 180, 120),
        dtype=np.uint8,
    )

    for _ in range(350):
        x = int(rng.integers(20, 620))
        y = int(rng.integers(65, 430))
        radius = int(rng.integers(3, 10))

        cv2.circle(
            background,
            (x, y),
            radius,
            (200, 90, 30),
            -1,
        )

    foreground = np.zeros_like(background)

    for _ in range(100):
        x = int(rng.integers(120, 500))
        y = int(rng.integers(160, 370))
        radius = int(rng.integers(4, 12))

        color = (
            int(rng.integers(10, 60)),
            int(rng.integers(90, 220)),
            int(rng.integers(100, 255)),
        )

        cv2.circle(
            foreground,
            (x, y),
            radius,
            color,
            -1,
        )

    return background, foreground


def compose_scene(background, foreground):
    image = background.copy()
    mask = np.any(foreground != 0, axis=2)
    image[mask] = foreground[mask]
    return image


@pytest.mark.parametrize(
    ("scale", "tx", "ty"),
    [
        (1.25, -60, -40),
        (1.40, -100, -80),
        (1.00, -100, 0),
        (1.00, 80, 0),
    ],
)
def test_reject_insufficient_foreground_features(scale, tx, ty):
    background, foreground = layered_scene()

    reference = compose_scene(background, foreground)

    matrix = np.float32(
        [
            [scale, 0, tx],
            [0, scale, ty],
        ],
    )

    moved = cv2.warpAffine(
        foreground,
        matrix,
        (640, 480),
    )

    observation = compose_scene(background, moved)

    transform = CameraRegistrar().register(
        reference,
        observation,
    )

    assert transform is None


def test_register_stationary_layered_scene():
    background, foreground = layered_scene()
    image = compose_scene(background, foreground)

    transform = CameraRegistrar().register(image, image)

    assert transform is not None
    assert transform.is_identity()


def textured_layered_scene():
    background, _ = layered_scene()
    rng = np.random.default_rng(456)

    foreground = np.zeros_like(background)

    for x, y in (
        (100, 100),
        (280, 100),
        (460, 100),
        (100, 260),
        (280, 260),
        (460, 260),
    ):
        patch = np.full(
            (110, 110, 3),
            (30, 130, 210),
            dtype=np.uint8,
        )

        for _ in range(70):
            cx = int(rng.integers(8, 102))
            cy = int(rng.integers(8, 102))
            radius = int(rng.integers(2, 9))

            color = (
                int(rng.integers(10, 60)),
                int(rng.integers(80, 240)),
                int(rng.integers(100, 255)),
            )

            cv2.circle(
                patch,
                (cx, cy),
                radius,
                color,
                -1,
            )

        foreground[y : y + 110, x : x + 110] = patch

    return background, foreground


@pytest.mark.parametrize(
    ("scale", "tx", "ty"),
    [
        (1.25, -60, -40),
        (1.40, -100, -80),
        (1.00, -100, 0),
        (1.00, 80, 0),
    ],
)
def test_register_textured_moving_foreground(scale, tx, ty):
    background, foreground = textured_layered_scene()

    reference = compose_scene(background, foreground)

    matrix = np.float32(
        [
            [scale, 0, tx],
            [0, scale, ty],
        ],
    )

    moved = cv2.warpAffine(
        foreground,
        matrix,
        (640, 480),
    )

    observation = compose_scene(background, moved)

    transform = CameraRegistrar().register(
        reference,
        observation,
    )

    assert transform is not None
    assert transform.scale == pytest.approx(scale, abs=0.02)
    assert transform.translation_x == pytest.approx(tx, abs=4)
    assert transform.translation_y == pytest.approx(ty, abs=4)
