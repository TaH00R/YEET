import pytest

from yeet.physics.collision import CollisionBox
from yeet.physics.collision_coordinates import to_collision_box
from yeet.physics.collision_planner import (
    evaluate_collision_aware_shot,
)
from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)


@pytest.fixture
def launch_model():
    return LaunchModel(
        LaunchModelKind.LINEAR,
        10,
        10,
    )


@pytest.fixture
def position_model():
    return LaunchPositionModel(
        (0, 0, 0),
        (0, 0, 0),
        60,
    )


@pytest.fixture
def obstacle():
    return CollisionBox(
        "wood",
        Point(90, -100),
        Point(110, 100),
    )


def test_coordinate_conversion():
    coordinates = SlingshotCoordinates(Point(100, 500))

    result = to_collision_box(
        "wood",
        BoundingBox(300, 400, 40, 60),
        coordinates,
    )

    assert result.identifier == "wood"
    assert result.minimum == Point(200, 40)
    assert result.maximum == Point(240, 100)


def test_scaled_coordinate_conversion():
    coordinates = SlingshotCoordinates(
        Point(100, 500),
        2,
    )

    result = to_collision_box(
        "wood",
        BoundingBox(300, 400, 40, 60),
        coordinates,
    )

    assert result.minimum == Point(100, 20)
    assert result.maximum == Point(120, 50)


def test_unobstructed_shot(
    launch_model,
    position_model,
):
    result = evaluate_collision_aware_shot(
        Point(200, 0),
        40,
        0,
        launch_model,
        position_model,
        200,
        [],
    )

    assert result is not None
    assert not result.blocked
    assert result.collision is None
    assert result.effective_flight_time == pytest.approx(0.5)
    assert result.effective_impact == result.plan.impact
    assert result.effective_miss == result.plan.miss_distance


def test_blocked_shot(
    launch_model,
    position_model,
    obstacle,
):
    result = evaluate_collision_aware_shot(
        Point(200, 0),
        40,
        0,
        launch_model,
        position_model,
        200,
        [obstacle],
    )

    assert result is not None
    assert result.blocked
    assert result.collision.obstacle == obstacle
    assert result.effective_flight_time == pytest.approx(0.225)
    assert result.effective_impact.x == pytest.approx(90)
    assert result.effective_miss > result.plan.miss_distance


def test_obstacle_beyond_target(
    launch_model,
    position_model,
):
    obstacle = CollisionBox(
        "wood",
        Point(250, -100),
        Point(270, 100),
    )

    result = evaluate_collision_aware_shot(
        Point(200, 0),
        40,
        0,
        launch_model,
        position_model,
        200,
        [obstacle],
    )

    assert result is not None
    assert not result.blocked


def test_radius_changes_collision(
    launch_model,
    position_model,
    obstacle,
):
    result = evaluate_collision_aware_shot(
        Point(200, 0),
        40,
        0,
        launch_model,
        position_model,
        200,
        [obstacle],
        radius=10,
    )

    assert result is not None
    assert result.blocked
    assert result.effective_impact.x == pytest.approx(80)
    assert result.effective_flight_time == pytest.approx(0.2)


def test_unreachable_target(
    launch_model,
    position_model,
):
    result = evaluate_collision_aware_shot(
        Point(-200, 0),
        40,
        0,
        launch_model,
        position_model,
        200,
        [],
    )

    assert result is None


@pytest.mark.parametrize(
    "radius",
    [-1, float("nan"), float("inf")],
)
def test_invalid_radius(
    launch_model,
    position_model,
    radius,
):
    with pytest.raises(ValueError):
        evaluate_collision_aware_shot(
            Point(200, 0),
            40,
            0,
            launch_model,
            position_model,
            200,
            [],
            radius,
        )
