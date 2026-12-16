from math import pi

import pytest

from yeet.physics.contact import (
    Contact,
    correct_penetration,
    resolve_contact,
)
from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.rigid_collision import circle_contact
from yeet.physics.vector import Vec2

ZERO = Vec2()


def body(
    identifier=1,
    position=ZERO,
    velocity=ZERO,
    mass=2.0,
    static=False,
    restitution=1.0,
    friction=0.0,
):
    return RigidBody(
        identifier=identifier,
        shape=BodyShape.CIRCLE,
        position=position,
        velocity=velocity,
        mass=mass,
        width=10,
        height=10,
        restitution=restitution,
        friction=friction,
        static=static,
    )


def test_vector_addition():
    assert Vec2(1, 2) + Vec2(3, 4) == Vec2(4, 6)


def test_vector_subtraction():
    assert Vec2(5, 6) - Vec2(1, 2) == Vec2(4, 4)


def test_vector_length():
    assert Vec2(3, 4).length == 5


def test_vector_dot():
    assert Vec2(1, 2).dot(Vec2(3, 4)) == 11


def test_vector_cross():
    assert Vec2(1, 0).cross(Vec2(0, 1)) == 1


def test_normalization():
    result = Vec2(3, 4).normalized()

    assert result.x == pytest.approx(0.6)
    assert result.y == pytest.approx(0.8)


def test_zero_normalization():
    with pytest.raises(ValueError):
        Vec2().normalized()


def test_circle_inertia():
    assert body().inertia == 25


def test_rectangle_inertia():
    item = RigidBody(
        identifier=1,
        shape=BodyShape.RECTANGLE,
        position=Vec2(),
        mass=12,
        width=4,
        height=3,
    )

    assert item.inertia == 25


def test_central_impulse():
    item = body()

    item.apply_impulse(
        Vec2(20, 0),
        Vec2(),
    )

    assert item.velocity == Vec2(10, 0)
    assert item.angular_velocity == 0


def test_off_center_impulse():
    item = body()

    item.apply_impulse(
        Vec2(20, 0),
        Vec2(0, 5),
    )

    assert item.velocity == Vec2(10, 0)

    assert item.angular_velocity == pytest.approx(-4)


def test_static_body_ignores_impulse():
    item = body(static=True)

    item.apply_impulse(
        Vec2(100, 100),
        Vec2(0, 5),
    )

    assert item.velocity == Vec2()
    assert item.angular_velocity == 0


def test_gravity_integration():
    item = body()

    item.integrate(
        gravity=10,
        dt=1,
    )

    assert item.position == Vec2(0, -5)
    assert item.velocity == Vec2(0, -10)


def test_angular_integration():
    item = body()

    item.angular_velocity = pi

    item.integrate(
        gravity=0,
        dt=0.5,
    )

    assert item.angle == pytest.approx(pi / 2)


def test_static_integration():
    item = body(static=True)

    item.integrate(
        gravity=233.456866,
        dt=1,
    )

    assert item.position == Vec2()


def test_separated_circles():
    first = body()

    second = body(
        identifier=2,
        position=Vec2(20, 0),
    )

    assert circle_contact(first, second) is None


def test_touching_circles():
    first = body()

    second = body(
        identifier=2,
        position=Vec2(10, 0),
    )

    contact = circle_contact(first, second)

    assert contact is not None
    assert contact.penetration == 0
    assert contact.normal == Vec2(1, 0)


def test_overlapping_circles():
    first = body()

    second = body(
        identifier=2,
        position=Vec2(8, 0),
    )

    contact = circle_contact(first, second)

    assert contact is not None
    assert contact.penetration == 2


def test_elastic_collision():
    first = body(
        velocity=Vec2(100, 0),
    )

    second = body(
        identifier=2,
        position=Vec2(10, 0),
    )

    contact = circle_contact(first, second)

    resolve_contact(contact)

    assert first.velocity.x == pytest.approx(0)
    assert second.velocity.x == pytest.approx(100)


@pytest.mark.parametrize(
    "restitution",
    [0.0, 0.2, 0.5, 0.8, 1.0],
)
def test_momentum_conservation(restitution):
    first = body(
        velocity=Vec2(100, 0),
        restitution=restitution,
    )

    second = body(
        identifier=2,
        position=Vec2(10, 0),
        mass=5,
        restitution=restitution,
    )

    before = first.momentum + second.momentum

    resolve_contact(circle_contact(first, second))

    after = first.momentum + second.momentum

    assert after.x == pytest.approx(before.x)
    assert after.y == pytest.approx(before.y)


@pytest.mark.parametrize(
    "restitution",
    [0.0, 0.2, 0.5, 0.8, 1.0],
)
def test_energy_not_created(restitution):
    first = body(
        velocity=Vec2(100, 0),
        restitution=restitution,
    )

    second = body(
        identifier=2,
        position=Vec2(10, 0),
        restitution=restitution,
    )

    before = first.kinetic_energy + second.kinetic_energy

    resolve_contact(circle_contact(first, second))

    after = first.kinetic_energy + second.kinetic_energy

    assert after <= before + 1e-8


def test_separating_contact():
    first = body(
        velocity=Vec2(-100, 0),
    )

    second = body(
        identifier=2,
        position=Vec2(10, 0),
    )

    result = resolve_contact(circle_contact(first, second))

    assert result.normal_impulse == 0
    assert first.velocity == Vec2(-100, 0)


def test_penetration_correction():
    first = body()

    second = body(
        identifier=2,
        position=Vec2(8, 0),
    )

    correct_penetration(
        circle_contact(first, second),
        percentage=1.0,
        slop=0.0,
    )

    assert (second.position - first.position).length == pytest.approx(10)


def test_friction_generates_rotation():
    first = body(
        velocity=Vec2(100, 50),
        friction=0.8,
    )

    second = body(
        identifier=2,
        position=Vec2(10, 0),
        friction=0.8,
    )

    result = resolve_contact(circle_contact(first, second))

    assert abs(result.friction_impulse) > 0

    assert abs(first.angular_velocity) > 0


def test_invalid_contact_normal():
    first = body()

    second = body(identifier=2)

    with pytest.raises(ValueError):
        Contact(
            first,
            second,
            Vec2(),
            Vec2(2, 0),
            0,
        )


@pytest.mark.parametrize(
    "mass",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_mass(mass):
    with pytest.raises(ValueError):
        body(mass=mass)
