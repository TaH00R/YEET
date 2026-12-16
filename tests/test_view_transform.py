import pytest

from yeet.world.geometry import BoundingBox, Point
from yeet.world.view_transform import ViewTransform


@pytest.mark.parametrize(
    "scale",
    [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
)
def test_origin_invariance(scale):
    origin = Point(511, 746)

    transform = ViewTransform(scale, origin)

    assert transform.to_canonical(origin) == origin
    assert transform.to_screen(origin) == origin


@pytest.mark.parametrize(
    "scale",
    [0.6, 0.9, 1.0, 1.1, 1.3],
)
@pytest.mark.parametrize(
    "point",
    [
        Point(530, 718),
        Point(1100, 600),
        Point(500, 800),
        Point(1800, 1000),
    ],
)
def test_point_roundtrip(scale, point):
    transform = ViewTransform(
        scale,
        Point(511, 746),
    )

    result = transform.to_screen(transform.to_canonical(point))

    assert result.x == pytest.approx(point.x)
    assert result.y == pytest.approx(point.y)


@pytest.mark.parametrize(
    "scale",
    [0.6, 0.9, 1.0, 1.1, 1.3],
)
@pytest.mark.parametrize(
    "distance",
    [30, 45, 59, 61, 90],
)
def test_distance_roundtrip(scale, distance):
    transform = ViewTransform(
        scale,
        Point(511, 746),
    )

    assert transform.canonical_distance(
        transform.screen_distance(distance)
    ) == pytest.approx(distance)


def test_identity_box():
    transform = ViewTransform(
        1.0,
        Point(511, 746),
    )

    bbox = BoundingBox(1000, 600, 40, 80)

    assert transform.canonical_box(bbox) == bbox


def test_zoomed_out_box():
    transform = ViewTransform(
        0.9,
        Point(500, 700),
    )

    bbox = BoundingBox(590, 610, 36, 72)

    result = transform.canonical_box(bbox)

    assert result == BoundingBox(600, 600, 40, 80)


def test_zoomed_in_box():
    transform = ViewTransform(
        1.2,
        Point(500, 700),
    )

    bbox = BoundingBox(620, 580, 48, 96)

    result = transform.canonical_box(bbox)

    assert result == BoundingBox(600, 600, 40, 80)


def test_small_box_preserved():
    transform = ViewTransform(
        1.3,
        Point(500, 700),
    )

    result = transform.canonical_box(BoundingBox(600, 600, 1, 1))

    assert result.width >= 1
    assert result.height >= 1


def test_ground_normalization():
    transform = ViewTransform(
        0.9,
        Point(500, 700),
    )

    assert transform.canonical_ground(790) == pytest.approx(800)


@pytest.mark.parametrize(
    "scale",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_scale(scale):
    with pytest.raises(ValueError):
        ViewTransform(
            scale,
            Point(511, 746),
        )
