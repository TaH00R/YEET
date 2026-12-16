import pytest

from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotDomain,
    evaluate_shot,
)
from yeet.physics.view_scaling import scale_physics
from yeet.world.geometry import Point


@pytest.fixture
def models():
    return (
        LaunchModel(
            kind=LaunchModelKind.ROTATED,
            gain_x=8.884685912862913,
            gain_y=8.884685912862913,
            maximum_speed=541.9658406846377,
            rotation=0.016212551135284546,
        ),
        LaunchPositionModel(
            coefficients_x=(-0.8, 0.1, -5.0),
            coefficients_y=(0.1, -0.8, 3.0),
            saturation_distance=61.0,
        ),
        ShotDomain(),
        233.456866,
    )


def test_identity_scale(models):
    result = scale_physics(*models, 1.0)

    assert result.launch_model == models[0]
    assert result.position_model == models[1]
    assert result.domain == models[2]
    assert result.gravity == models[3]


@pytest.mark.parametrize("scale", [0.7, 0.8, 0.9, 1.1, 1.3])
def test_scaled_gravity(models, scale):
    result = scale_physics(*models, scale)

    assert result.gravity == pytest.approx(models[3] * scale)


@pytest.mark.parametrize("scale", [0.7, 0.9, 1.1, 1.3])
@pytest.mark.parametrize("distance", [30, 45, 59, 61, 75, 90])
def test_velocity_invariance(models, scale, distance):
    result = scale_physics(*models, scale)

    pullback = Point(distance * 0.8, distance * 0.6)

    original = models[0].predict(pullback)

    scaled = result.launch_model.predict(
        Point(
            pullback.x * scale,
            pullback.y * scale,
        )
    )

    assert scaled.x == pytest.approx(original.x * scale)
    assert scaled.y == pytest.approx(original.y * scale)


@pytest.mark.parametrize("scale", [0.7, 0.9, 1.1, 1.3])
@pytest.mark.parametrize("distance", [30, 59, 61, 90])
def test_position_invariance(models, scale, distance):
    result = scale_physics(*models, scale)

    pullback = Point(distance * 0.8, distance * 0.6)

    original = models[1].predict(pullback)

    scaled = result.position_model.predict(
        Point(
            pullback.x * scale,
            pullback.y * scale,
        )
    )

    assert scaled.x == pytest.approx(original.x * scale)
    assert scaled.y == pytest.approx(original.y * scale)


@pytest.mark.parametrize("scale", [0.7, 0.9, 1.1, 1.3])
def test_domain_scaling(models, scale):
    result = scale_physics(*models, scale)

    assert result.domain.minimum_distance == pytest.approx(30 * scale)

    assert result.domain.maximum_distance == pytest.approx(90 * scale)

    assert result.domain.minimum_angle == 15
    assert result.domain.maximum_angle == 75


@pytest.mark.parametrize("scale", [0.7, 0.9, 1.1, 1.3])
def test_trajectory_invariance(models, scale):
    launch, position, _, gravity = models

    target = Point(600, 100)

    original = evaluate_shot(
        target,
        59,
        17.2,
        launch,
        position,
        gravity,
    )

    result = scale_physics(*models, scale)

    scaled = evaluate_shot(
        Point(
            target.x * scale,
            target.y * scale,
        ),
        59 * scale,
        17.2,
        result.launch_model,
        result.position_model,
        result.gravity,
    )

    assert original is not None
    assert scaled is not None

    assert scaled.flight_time == pytest.approx(original.flight_time)

    assert scaled.impact.x == pytest.approx(original.impact.x * scale)

    assert scaled.impact.y == pytest.approx(original.impact.y * scale)

    assert scaled.miss_distance == pytest.approx(original.miss_distance * scale)


@pytest.mark.parametrize(
    "scale",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_scale(models, scale):
    with pytest.raises(ValueError):
        scale_physics(*models, scale)
