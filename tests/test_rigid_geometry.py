from math import pi

import pytest

from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.rigid_geometry import (
    Projection,
    body_axes,
    body_bounds,
    closest_rectangle_point,
    project_body,
    rectangle_vertices,
    to_local,
    to_world,
)
from yeet.physics.vector import Vec2

ZERO = Vec2()


def rectangle(
    position=ZERO,
    width=20,
    height=10,
    angle=0.0,
):
    return RigidBody(
        identifier=1,
        shape=BodyShape.RECTANGLE,
        position=position,
        width=width,
        height=height,
        mass=2.0,
        angle=angle,
    )


def assert_vector(actual, expected):
    assert actual.x == pytest.approx(expected.x)
    assert actual.y == pytest.approx(expected.y)


@pytest.mark.parametrize(
    "angle",
    [0, pi / 6, pi / 4, pi / 2, pi, -pi / 3],
)
def test_axes_are_orthonormal(angle):
    first, second = body_axes(rectangle(angle=angle))

    assert first.length == pytest.approx(1)
    assert second.length == pytest.approx(1)
    assert first.dot(second) == pytest.approx(0)


@pytest.mark.parametrize(
    "angle",
    [0, pi / 6, pi / 2, pi, -pi / 4],
)
def test_coordinate_roundtrip(angle):
    body = rectangle(
        position=Vec2(100, 200),
        angle=angle,
    )

    point = Vec2(7, -3)

    assert_vector(
        to_local(
            body,
            to_world(body, point),
        ),
        point,
    )


def test_axis_aligned_vertices():
    assert rectangle_vertices(rectangle()) == (
        Vec2(-10, -5),
        Vec2(10, -5),
        Vec2(10, 5),
        Vec2(-10, 5),
    )


def test_rotated_vertices():
    vertices = rectangle_vertices(rectangle(angle=pi / 2))

    assert_vector(
        vertices[0],
        Vec2(5, -10),
    )


def test_rectangle_projection():
    projection = project_body(
        rectangle(),
        Vec2(1, 0),
    )

    assert projection == Projection(-10, 10)


def test_rotated_projection():
    projection = project_body(
        rectangle(angle=pi / 2),
        Vec2(1, 0),
    )

    assert projection.minimum == pytest.approx(-5)
    assert projection.maximum == pytest.approx(5)


def test_circle_projection():
    body = RigidBody(
        identifier=1,
        shape=BodyShape.CIRCLE,
        position=Vec2(20, 30),
        width=10,
        height=10,
        mass=1,
    )

    assert project_body(
        body,
        Vec2(1, 0),
    ) == Projection(15, 25)


def test_projection_overlap():
    assert Projection(0, 10).overlap(Projection(8, 20)) == 2


def test_projection_separation():
    assert Projection(0, 10).overlap(Projection(15, 20)) == -5


def test_projection_containment():
    assert Projection(-10, 10).overlap(Projection(-2, 2)) == 12


def test_rotated_bounds():
    bounds = body_bounds(rectangle(angle=pi / 2))

    assert_vector(
        bounds.minimum,
        Vec2(-5, -10),
    )

    assert_vector(
        bounds.maximum,
        Vec2(5, 10),
    )


def test_closest_point_outside():
    point = closest_rectangle_point(
        rectangle(),
        Vec2(20, 0),
    )

    assert point == Vec2(10, 0)


def test_closest_point_inside():
    point = closest_rectangle_point(
        rectangle(),
        Vec2(2, 3),
    )

    assert point == Vec2(2, 3)


def test_closest_rotated_point():
    point = closest_rectangle_point(
        rectangle(angle=pi / 2),
        Vec2(20, 0),
    )

    assert_vector(
        point,
        Vec2(5, 0),
    )
