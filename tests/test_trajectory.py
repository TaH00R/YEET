import pytest

from yeet.physics import Projectile, Trajectory
from yeet.world.geometry import Point


@pytest.fixture
def trajectory():
    return Trajectory(
        Projectile(
            Point(0, 0),
            Point(10, 20),
            10,
        )
    )


def test_apex_time(trajectory):
    assert trajectory.apex_time() == 2


def test_apex(trajectory):
    assert trajectory.apex() == Point(20, 20)


def test_maximum_height(trajectory):
    assert trajectory.maximum_height() == 20


def test_landing_time(trajectory):
    assert trajectory.landing_time() == 4


def test_landing_position(trajectory):
    assert trajectory.landing_position() == Point(40, 0)


def test_horizontal_range(trajectory):
    assert trajectory.horizontal_range() == 40


def test_elevated_launch():
    trajectory = Trajectory(
        Projectile(
            Point(5, 20),
            Point(10, 0),
            10,
        )
    )

    assert trajectory.landing_time() == 2
    assert trajectory.landing_position() == Point(25, 0)
    assert trajectory.horizontal_range() == 20


def test_elevated_ground(trajectory):
    assert trajectory.landing_time(15) == 3
    assert trajectory.landing_position(15) == Point(30, 15)


def test_ground_at_apex(trajectory):
    assert trajectory.landing_time(20) == 2


def test_unreachable_ground(trajectory):
    assert trajectory.landing_time(21) is None
    assert trajectory.landing_position(21) is None
    assert trajectory.horizontal_range(21) is None


def test_downward_launch():
    trajectory = Trajectory(
        Projectile(
            Point(0, 15),
            Point(10, -10),
            10,
        )
    )

    assert trajectory.apex_time() == 0
    assert trajectory.maximum_height() == 15
    assert trajectory.landing_time() == 1


def test_downward_unreachable_height():
    trajectory = Trajectory(
        Projectile(
            Point(0, 0),
            Point(10, -20),
            10,
        )
    )

    assert trajectory.landing_time(10) is None


def test_horizontal_launch():
    trajectory = Trajectory(
        Projectile(
            Point(0, 0),
            Point(10, 0),
            10,
        )
    )

    assert trajectory.apex_time() == 0
    assert trajectory.landing_time() == 0


def test_leftward_launch():
    trajectory = Trajectory(
        Projectile(
            Point(0, 0),
            Point(-10, 20),
            10,
        )
    )

    assert trajectory.horizontal_range() == -40


def test_sample_at(trajectory):
    sample = trajectory.sample_at(2)

    assert sample.time == 2
    assert sample.position == Point(20, 20)
    assert sample.velocity == Point(10, 0)
    assert sample.speed == 10


def test_sample_speed(trajectory):
    sample = trajectory.sample_at(0)

    assert sample.speed == pytest.approx(500**0.5)


def test_sampling(trajectory):
    samples = trajectory.sample(4, 5)

    assert len(samples) == 5
    assert [sample.time for sample in samples] == [0, 1, 2, 3, 4]
    assert samples[0].position == Point(0, 0)
    assert samples[2].position == Point(20, 20)
    assert samples[-1].position == Point(40, 0)


def test_sampling_minimum_count(trajectory):
    samples = trajectory.sample(4, 2)

    assert len(samples) == 2
    assert samples[0].time == 0
    assert samples[-1].time == 4


def test_zero_duration(trajectory):
    samples = trajectory.sample(0, 3)

    assert all(sample.time == 0 for sample in samples)
    assert all(sample.position == Point(0, 0) for sample in samples)


def test_sample_until_landing(trajectory):
    samples = trajectory.sample_until_landing(101)

    assert len(samples) == 101
    assert samples[0].time == 0
    assert samples[-1].time == 4
    assert samples[-1].position == Point(40, 0)


def test_sample_unreachable_landing(trajectory):
    with pytest.raises(ValueError):
        trajectory.sample_until_landing(10, 100)


def test_numerical_stability():
    trajectory = Trajectory(
        Projectile(
            Point(0, 1),
            Point(10, -1e8),
            10,
        )
    )

    time = trajectory.landing_time()

    assert time is not None
    assert time == pytest.approx(1e-8, abs=1e-15)
    assert trajectory.projectile.position_at(time).y == (pytest.approx(0, abs=1e-12))


@pytest.mark.parametrize(
    "ground",
    [float("nan"), float("inf"), float("-inf")],
)
def test_invalid_ground(trajectory, ground):
    with pytest.raises(ValueError):
        trajectory.landing_time(ground)


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_duration(trajectory, duration):
    with pytest.raises(ValueError):
        trajectory.sample(duration, 10)


@pytest.mark.parametrize("count", [-1, 0, 1])
def test_invalid_count(trajectory, count):
    with pytest.raises(ValueError):
        trajectory.sample(4, count)


@pytest.mark.parametrize("count", [2.5, True])
def test_invalid_count_type(trajectory, count):
    with pytest.raises(TypeError):
        trajectory.sample(4, count)
