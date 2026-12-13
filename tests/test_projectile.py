import pytest

from yeet.physics import Projectile
from yeet.world.geometry import Point


def test_initial_state():
    shot = Projectile(Point(2, 3), Point(10, 20), 10)

    assert shot.position_at(0) == shot.origin
    assert shot.velocity_at(0) == shot.velocity


def test_position():
    shot = Projectile(Point(2, 3), Point(10, 20), 10)

    assert shot.position_at(2) == Point(22, 23)


def test_apex():
    shot = Projectile(Point(0, 0), Point(10, 20), 10)

    assert shot.velocity_at(2) == Point(10, 0)
    assert shot.position_at(2) == Point(20, 20)


def test_equal_height_landing():
    shot = Projectile(Point(0, 0), Point(10, 20), 10)

    assert shot.position_at(4) == Point(40, 0)
    assert shot.velocity_at(4) == Point(10, -20)


def test_angle():
    shot = Projectile.from_angle(
        Point(0, 0),
        20,
        45,
        10,
    )

    assert shot.velocity.as_tuple() == pytest.approx((14.1421356, 14.1421356))


@pytest.mark.parametrize(
    "gravity",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_gravity(gravity):
    with pytest.raises(ValueError):
        Projectile(
            Point(0, 0),
            Point(1, 1),
            gravity,
        )


@pytest.mark.parametrize(
    "time",
    [-1, float("nan"), float("inf")],
)
@pytest.mark.parametrize(
    "method",
    ["position_at", "velocity_at"],
)
def test_invalid_time(time, method):
    shot = Projectile(Point(0, 0), Point(1, 1), 10)

    with pytest.raises(ValueError):
        getattr(shot, method)(time)


@pytest.mark.parametrize(
    "speed",
    [-1, float("nan"), float("inf")],
)
def test_invalid_speed(speed):
    with pytest.raises(ValueError):
        Projectile.from_angle(
            Point(0, 0),
            speed,
            45,
            10,
        )


@pytest.mark.parametrize(
    "angle",
    [float("nan"), float("inf")],
)
def test_invalid_angle(angle):
    with pytest.raises(ValueError):
        Projectile.from_angle(
            Point(0, 0),
            20,
            angle,
            10,
        )
