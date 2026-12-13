from dataclasses import FrozenInstanceError

import pytest

from yeet.world.geometry import (
    BoundingBox,
    FrameSize,
    Point,
    SlingshotCoordinates,
    denormalize_point,
    normalize_point,
)


def test_point_distance():
    assert Point(0, 0).distance_to(Point(3, 4)) == 5


def test_point_tuple():
    assert Point(10, 20).as_tuple() == (10, 20)


def test_point_immutable():
    point = Point(10, 20)

    with pytest.raises(FrozenInstanceError):
        point.x = 30


@pytest.mark.parametrize(
    "x,y",
    [
        (float("nan"), 0),
        (0, float("inf")),
        (float("-inf"), 0),
    ],
)
def test_invalid_point(x, y):
    with pytest.raises(ValueError):
        Point(x, y)


def test_frame_area():
    assert FrameSize(1840, 1053).area == 1_937_520


@pytest.mark.parametrize(
    "width,height",
    [
        (0, 100),
        (100, 0),
        (-1, 100),
        (100, -1),
        (True, 100),
        (100.5, 200),
    ],
)
def test_invalid_frame(width, height):
    with pytest.raises(ValueError):
        FrameSize(width, height)


@pytest.mark.parametrize(
    "point,expected",
    [
        (Point(0, 0), True),
        (Point(99, 99), True),
        (Point(100, 99), False),
        (Point(99, 100), False),
        (Point(-1, 0), False),
    ],
)
def test_frame_contains(point, expected):
    frame = FrameSize(100, 100)

    assert frame.contains(point) is expected


def test_bbox_properties():
    bbox = BoundingBox(10, 20, 30, 40)

    assert bbox.right == 40
    assert bbox.bottom == 60
    assert bbox.area == 1200
    assert bbox.center == Point(25, 40)
    assert bbox.as_tuple() == (10, 20, 30, 40)


@pytest.mark.parametrize(
    "width,height",
    [
        (0, 10),
        (10, 0),
        (-1, 10),
        (10, -1),
        (1.5, 10),
    ],
)
def test_invalid_bbox(width, height):
    with pytest.raises(ValueError):
        BoundingBox(0, 0, width, height)


@pytest.mark.parametrize(
    "point,expected",
    [
        (Point(10, 10), True),
        (Point(19, 19), True),
        (Point(20, 20), False),
        (Point(9, 10), False),
    ],
)
def test_bbox_contains(point, expected):
    bbox = BoundingBox(10, 10, 10, 10)

    assert bbox.contains(point) is expected


def test_bbox_intersection():
    first = BoundingBox(0, 0, 10, 10)
    second = BoundingBox(5, 5, 10, 10)

    assert first.intersection_area(second) == 25


def test_bbox_iou():
    first = BoundingBox(0, 0, 10, 10)
    second = BoundingBox(5, 5, 10, 10)

    assert first.iou(second) == pytest.approx(25 / 175)


def test_bbox_identical():
    bbox = BoundingBox(0, 0, 10, 10)

    assert bbox.iou(bbox) == 1


def test_bbox_disjoint():
    first = BoundingBox(0, 0, 10, 10)
    second = BoundingBox(20, 20, 10, 10)

    assert first.iou(second) == 0


def test_bbox_clip():
    bbox = BoundingBox(-10, -5, 30, 20)

    assert bbox.clip(FrameSize(100, 100)) == BoundingBox(0, 0, 20, 15)


def test_bbox_clip_right_bottom():
    bbox = BoundingBox(90, 90, 20, 30)

    assert bbox.clip(FrameSize(100, 100)) == BoundingBox(90, 90, 10, 10)


def test_bbox_clip_outside():
    bbox = BoundingBox(200, 200, 10, 10)

    assert bbox.clip(FrameSize(100, 100)) is None


def test_normalize_point():
    frame = FrameSize(200, 100)

    assert normalize_point(
        Point(100, 25),
        frame,
    ) == Point(0.5, 0.25)


def test_denormalize_point():
    frame = FrameSize(200, 100)

    assert denormalize_point(
        Point(0.5, 0.25),
        frame,
    ) == Point(100, 25)


def test_normalization_roundtrip():
    frame = FrameSize(1840, 1053)
    point = Point(1147.24, 679.69)

    result = denormalize_point(
        normalize_point(point, frame),
        frame,
    )

    assert result.as_tuple() == pytest.approx(point.as_tuple())


def test_normalization_resolution_invariance():
    first = normalize_point(
        Point(100, 50),
        FrameSize(200, 100),
    )

    second = normalize_point(
        Point(200, 100),
        FrameSize(400, 200),
    )

    assert first == second


def test_slingshot_origin():
    coordinates = SlingshotCoordinates(
        Point(511, 738.5),
    )

    assert coordinates.to_relative(coordinates.origin) == Point(0, 0)


def test_slingshot_relative():
    coordinates = SlingshotCoordinates(
        Point(511, 738.5),
    )

    result = coordinates.to_relative(Point(1147.24, 679.69))

    assert result.as_tuple() == pytest.approx((636.24, 58.81))


def test_relative_y_direction():
    coordinates = SlingshotCoordinates(
        Point(100, 100),
    )

    assert coordinates.to_relative(Point(100, 50)) == Point(0, 50)

    assert coordinates.to_relative(Point(100, 150)) == Point(0, -50)


@pytest.mark.parametrize(
    "scale",
    [0.6, 0.8, 1.0, 1.2, 1.3],
)
def test_slingshot_roundtrip(scale):
    coordinates = SlingshotCoordinates(
        Point(511, 738.5),
        scale,
    )

    point = Point(1147.24, 679.69)

    result = coordinates.to_screen(coordinates.to_relative(point))

    assert result.as_tuple() == pytest.approx(point.as_tuple())


def test_slingshot_scale_invariance():
    first = SlingshotCoordinates(
        Point(100, 100),
        1,
    )

    second = SlingshotCoordinates(
        Point(200, 200),
        2,
    )

    assert first.to_relative(Point(150, 75)) == second.to_relative(Point(300, 150))


@pytest.mark.parametrize(
    "scale",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_scale(scale):
    with pytest.raises(ValueError):
        SlingshotCoordinates(
            Point(0, 0),
            scale,
        )
