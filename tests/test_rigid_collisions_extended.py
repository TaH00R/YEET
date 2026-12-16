from math import pi, sqrt

import pytest

from yeet.physics.contact import (
    correct_penetration,
    resolve_contact,
)
from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.rigid_collision import (
    circle_rectangle_contact,
    collide_bodies,
    intersection_polygon,
    rectangle_manifold,
)
from yeet.physics.vector import Vec2

ZERO = Vec2()


def circle(
    identifier=1,
    position=ZERO,
    radius=5,
    static=False,
    velocity=ZERO,
):
    return RigidBody(
        identifier=identifier,
        shape=BodyShape.CIRCLE,
        position=position,
        mass=2.0,
        width=radius * 2,
        height=radius * 2,
        static=static,
        velocity=velocity,
    )


def rectangle(
    identifier=2,
    position=ZERO,
    width=20,
    height=10,
    angle=0,
    static=False,
):
    return RigidBody(
        identifier=identifier,
        shape=BodyShape.RECTANGLE,
        position=position,
        mass=5.0,
        width=width,
        height=height,
        angle=angle,
        static=static,
    )


def test_circle_rectangle_separated():
    assert (
        circle_rectangle_contact(
            circle(position=Vec2(30, 0)),
            rectangle(),
        )
        is None
    )


def test_circle_rectangle_touching():
    contact = circle_rectangle_contact(
        circle(position=Vec2(15, 0)),
        rectangle(),
    )

    assert contact is not None
    assert contact.penetration == 0
    assert contact.normal == Vec2(-1, 0)


def test_circle_rectangle_overlap():
    contact = circle_rectangle_contact(
        circle(position=Vec2(13, 0)),
        rectangle(),
    )

    assert contact.penetration == 2
    assert contact.normal == Vec2(-1, 0)


def test_circle_rectangle_corner():
    contact = circle_rectangle_contact(
        circle(position=Vec2(13, 8)),
        rectangle(),
    )

    assert contact is not None

    assert contact.penetration == pytest.approx(5 - sqrt(18))

    assert contact.point == Vec2(10, 5)


def test_circle_rectangle_corner_miss():
    assert (
        circle_rectangle_contact(
            circle(position=Vec2(14, 9)),
            rectangle(),
        )
        is None
    )


def test_circle_inside_rectangle():
    contact = circle_rectangle_contact(
        circle(position=Vec2(0, 4)),
        rectangle(),
    )

    assert contact.normal == Vec2(0, -1)
    assert contact.penetration == 6


def test_contained_circle_correction():
    first = circle(
        position=Vec2(0, 4),
    )

    second = rectangle(static=True)

    contact = circle_rectangle_contact(
        first,
        second,
    )

    correct_penetration(
        contact,
        percentage=1,
        slop=0,
    )

    assert first.position.y == pytest.approx(10)


def test_rotated_rectangle_collision():
    contact = circle_rectangle_contact(
        circle(position=Vec2(8, 0)),
        rectangle(angle=pi / 2),
    )

    assert contact is not None

    assert contact.penetration == pytest.approx(2)

    assert contact.normal.x == pytest.approx(-1)
    assert contact.normal.y == pytest.approx(0)


def test_rectangle_separation():
    assert (
        rectangle_manifold(
            rectangle(identifier=1),
            rectangle(position=Vec2(30, 0)),
        )
        is None
    )


def test_rectangle_touching():
    manifold = rectangle_manifold(
        rectangle(identifier=1),
        rectangle(position=Vec2(20, 0)),
    )

    assert manifold is not None
    assert manifold.penetration == 0
    assert len(manifold.points) == 2


def test_rectangle_horizontal_overlap():
    manifold = rectangle_manifold(
        rectangle(identifier=1),
        rectangle(position=Vec2(18, 0)),
    )

    assert manifold.penetration == pytest.approx(2)
    assert manifold.normal == Vec2(1, 0)


def test_rectangle_vertical_overlap():
    manifold = rectangle_manifold(
        rectangle(identifier=1),
        rectangle(position=Vec2(0, 8)),
    )

    assert manifold.penetration == pytest.approx(2)
    assert manifold.normal == Vec2(0, 1)


def test_rectangle_corner_touch():
    manifold = rectangle_manifold(
        rectangle(identifier=1),
        rectangle(position=Vec2(20, 10)),
    )

    assert manifold is not None
    assert manifold.penetration == 0
    assert len(manifold.points) == 1


def test_rectangle_containment():
    first = rectangle(
        identifier=1,
        width=20,
        height=20,
    )

    second = rectangle(
        width=4,
        height=4,
    )

    manifold = rectangle_manifold(
        first,
        second,
    )

    assert manifold.penetration == pytest.approx(12)


@pytest.mark.parametrize(
    "angle",
    [pi / 12, pi / 6, pi / 4, pi / 2],
)
def test_rotated_rectangle_overlap(angle):
    manifold = rectangle_manifold(
        rectangle(identifier=1),
        rectangle(
            position=Vec2(8, 2),
            angle=angle,
        ),
    )

    assert manifold is not None
    assert manifold.penetration >= 0
    assert manifold.normal.length == pytest.approx(1)


@pytest.mark.parametrize(
    "angle",
    [0, pi / 6, pi / 4, pi / 2],
)
def test_rotated_rectangle_separated(angle):
    assert (
        rectangle_manifold(
            rectangle(identifier=1),
            rectangle(
                position=Vec2(100, 100),
                angle=angle,
            ),
        )
        is None
    )


def test_manifold_support_points():
    manifold = rectangle_manifold(
        rectangle(identifier=1),
        rectangle(position=Vec2(0, 9)),
    )

    assert len(manifold.points) == 2

    assert sorted(point.x for point in manifold.points) == [-10, 10]

    assert all(point.y == pytest.approx(4.5) for point in manifold.points)


def test_intersection_polygon():
    points = intersection_polygon(
        rectangle(identifier=1),
        rectangle(position=Vec2(10, 0)),
    )

    assert len(points) == 4

    assert min(point.x for point in points) == 0
    assert max(point.x for point in points) == 10


def test_dispatch_circle_circle():
    manifold = collide_bodies(
        circle(),
        circle(
            identifier=2,
            position=Vec2(8, 0),
        ),
    )

    assert manifold is not None
    assert len(manifold.points) == 1


def test_dispatch_circle_rectangle():
    manifold = collide_bodies(
        circle(position=Vec2(13, 0)),
        rectangle(),
    )

    assert manifold is not None
    assert manifold.normal == Vec2(-1, 0)


def test_dispatch_rectangle_circle():
    manifold = collide_bodies(
        rectangle(),
        circle(position=Vec2(13, 0)),
    )

    assert manifold is not None
    assert manifold.normal == Vec2(1, 0)


def test_dispatch_rectangle_rectangle():
    manifold = collide_bodies(
        rectangle(identifier=1),
        rectangle(position=Vec2(18, 0)),
    )

    assert manifold is not None
    assert len(manifold.points) == 2


def test_dispatch_static_pair():
    assert (
        collide_bodies(
            rectangle(identifier=1, static=True),
            rectangle(static=True),
        )
        is None
    )


def test_dispatch_same_body():
    item = circle()

    assert collide_bodies(item, item) is None


def test_manifold_flip():
    first = circle(position=Vec2(13, 0))
    second = rectangle()

    manifold = collide_bodies(first, second)

    flipped = manifold.flipped()

    assert flipped.first is second
    assert flipped.second is first
    assert flipped.normal == -manifold.normal
    assert flipped.points == manifold.points


def test_manifold_contacts():
    manifold = rectangle_manifold(
        rectangle(identifier=1),
        rectangle(position=Vec2(0, 9)),
    )

    contacts = manifold.contacts()

    assert len(contacts) == 2

    assert all(contact.normal == manifold.normal for contact in contacts)


def test_circle_static_rectangle_impulse():
    first = circle(
        position=Vec2(15, 0),
        velocity=Vec2(-100, 0),
    )

    second = rectangle(static=True)

    manifold = collide_bodies(
        first,
        second,
    )

    result = resolve_contact(manifold.contacts()[0])

    assert result.normal_impulse > 0
    assert first.velocity.x > 0
    assert second.velocity == ZERO


def test_broadphase_false_positive_rejected():
    first = circle(
        position=Vec2(14, 9),
    )

    second = rectangle()

    assert (
        collide_bodies(
            first,
            second,
        )
        is None
    )
