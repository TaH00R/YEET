import pytest

from yeet.physics.launch_model import LaunchModel, LaunchModelKind
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.planning.trajectory_identity import (
    TrajectoryIdentity,
    TrajectoryMemory,
    trajectory_identity,
)


@pytest.fixture
def models():
    launch = LaunchModel(
        kind=LaunchModelKind.ROTATED,
        gain_x=8.884685912862913,
        gain_y=8.884685912862913,
        maximum_speed=541.9658406846377,
        rotation=0.016212551135284546,
    )

    position = LaunchPositionModel(
        coefficients_x=(-0.8, 0.0, 0.0),
        coefficients_y=(0.0, -0.8, 0.0),
        saturation_distance=61.0,
    )

    return launch, position


@pytest.mark.parametrize(
    "distance",
    [62.2, 63.6, 67.8, 74.2, 90.0],
)
def test_saturated_equivalence(models, distance):
    first = trajectory_identity(
        63.6,
        15.2,
        *models,
    )

    second = trajectory_identity(
        distance,
        15.2,
        *models,
    )

    assert first.equivalent(second)


def test_different_angle(models):
    first = trajectory_identity(
        63.6,
        15.2,
        *models,
    )

    second = trajectory_identity(
        63.6,
        16.2,
        *models,
    )

    assert not first.equivalent(second)


def test_unsaturated_distance(models):
    first = trajectory_identity(
        63.6,
        15.2,
        *models,
    )

    second = trajectory_identity(
        55.0,
        15.2,
        *models,
    )

    assert not first.equivalent(second)


def test_memory_initialization(models):
    memory = TrajectoryMemory(
        *models,
        [(63.6, 15.2)],
    )

    assert memory.contains(74.2, 15.2)
    assert not memory.contains(63.6, 18.2)


def test_memory_update(models):
    memory = TrajectoryMemory(*models)

    assert not memory.contains(63.6, 15.2)

    memory.add(63.6, 15.2)

    assert memory.contains(74.2, 15.2)


def test_position_difference():
    first = TrajectoryIdentity(
        0,
        0,
        500,
        100,
    )

    second = TrajectoryIdentity(
        5,
        0,
        500,
        100,
    )

    assert not first.equivalent(second)


def test_velocity_difference():
    first = TrajectoryIdentity(
        0,
        0,
        500,
        100,
    )

    second = TrajectoryIdentity(
        0,
        0,
        510,
        100,
    )

    assert not first.equivalent(second)


@pytest.mark.parametrize(
    "distance",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_distance(models, distance):
    with pytest.raises(ValueError):
        trajectory_identity(
            distance,
            15.2,
            *models,
        )
