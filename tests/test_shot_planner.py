from math import cos, radians, sin

import pytest

from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    PositionSample,
    ShotDomain,
    evaluate_shot,
    fit_position_model,
    plan_shot,
)
from yeet.world.geometry import Point


@pytest.fixture
def launch_model():
    return LaunchModel(
        LaunchModelKind.ROTATED,
        9,
        9,
        540,
        radians(1.2),
    )


@pytest.fixture
def position_model():
    return LaunchPositionModel(
        (-1, 0, 0),
        (0, -1, 0),
        60,
    )


def test_position_prediction(position_model):
    position = position_model.predict(Point(30, 40))

    assert position.as_tuple() == pytest.approx((-30, -40))


def test_position_saturation(position_model):
    position = position_model.predict(Point(60, 80))

    assert position.as_tuple() == pytest.approx((-36, -48))


def test_position_model_recovery(position_model):
    samples = []

    for distance in (30, 60, 90):
        for angle in (15, 45, 75):
            theta = radians(angle)

            pullback = Point(
                distance * cos(theta),
                distance * sin(theta),
            )

            samples.append(
                PositionSample(
                    pullback,
                    position_model.predict(pullback),
                )
            )

    result = fit_position_model(samples, 60)

    assert result.coefficients_x == pytest.approx(position_model.coefficients_x)

    assert result.coefficients_y == pytest.approx(position_model.coefficients_y)


def test_insufficient_position_samples():
    with pytest.raises(ValueError):
        fit_position_model([], 60)


def test_underdetermined_position_model():
    samples = [
        PositionSample(
            Point(distance, 0),
            Point(-distance, 0),
        )
        for distance in (30, 40, 50)
    ]

    with pytest.raises(ValueError):
        fit_position_model(samples, 60)


def test_evaluate_shot(
    launch_model,
    position_model,
):
    result = evaluate_shot(
        Point(500, 100),
        60,
        45,
        launch_model,
        position_model,
        230,
    )

    assert result is not None
    assert result.flight_time > 0
    assert result.impact.x == pytest.approx(500)


def test_plan_known_target(
    launch_model,
    position_model,
):
    pullback = Point(
        50 * cos(radians(45)),
        50 * sin(radians(45)),
    )

    origin = position_model.predict(pullback)
    velocity = launch_model.predict(pullback)

    time = 1.5

    target = Point(
        origin.x + velocity.x * time,
        origin.y + velocity.y * time - 0.5 * 230 * time**2,
    )

    plan = plan_shot(
        target,
        launch_model,
        position_model,
        230,
    )

    assert plan.miss_distance < 1


def test_plan_respects_domain(
    launch_model,
    position_model,
):
    domain = ShotDomain(40, 50, 30, 45)

    plan = plan_shot(
        Point(400, 100),
        launch_model,
        position_model,
        230,
        domain,
    )

    assert 40 <= plan.distance <= 50
    assert 30 <= plan.angle <= 45


def test_unreachable_target(
    launch_model,
    position_model,
):
    plan = plan_shot(
        Point(10000, 0),
        launch_model,
        position_model,
        230,
    )

    assert plan.miss_distance > 100


def test_target_behind_slingshot(
    launch_model,
    position_model,
):
    with pytest.raises(ValueError):
        plan_shot(
            Point(-1000, 0),
            launch_model,
            position_model,
            230,
        )


@pytest.mark.parametrize(
    "gravity",
    [0, -1, float("inf"), float("nan")],
)
def test_invalid_gravity(
    launch_model,
    position_model,
    gravity,
):
    with pytest.raises(ValueError):
        plan_shot(
            Point(400, 100),
            launch_model,
            position_model,
            gravity,
        )


def test_invalid_distance_domain():
    with pytest.raises(ValueError):
        ShotDomain(90, 30)


def test_invalid_angle_domain():
    with pytest.raises(ValueError):
        ShotDomain(30, 90, 75, 15)
