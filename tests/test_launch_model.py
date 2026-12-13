from math import cos, radians, sin

import pytest

from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
    LaunchSample,
    fit_launch_model,
    velocity_rmse,
)
from yeet.world.geometry import Point


def make_samples(model):
    samples = []

    for distance in (30, 60, 90):
        for angle in (15, 30, 45, 60, 75):
            theta = radians(angle)

            pullback = Point(
                distance * cos(theta),
                distance * sin(theta),
            )

            samples.append(
                LaunchSample(
                    pullback,
                    model.predict(pullback),
                )
            )

    return samples


def test_linear_prediction():
    model = LaunchModel(
        LaunchModelKind.LINEAR,
        9,
        9,
    )

    predicted = model.predict(Point(30, 40))

    assert predicted.as_tuple() == (pytest.approx((270, 360)))


def test_axis_prediction():
    model = LaunchModel(
        LaunchModelKind.AXIS,
        8,
        9,
    )

    predicted = model.predict(Point(30, 40))

    assert predicted.as_tuple() == (pytest.approx((240, 360)))


def test_saturation():
    model = LaunchModel(
        LaunchModelKind.SATURATING,
        9,
        9,
        540,
    )

    assert model.predict(Point(100, 0)).x == (pytest.approx(540))


def test_below_saturation():
    model = LaunchModel(
        LaunchModelKind.SATURATING,
        9,
        9,
        540,
    )

    assert model.predict(Point(30, 0)).x == (pytest.approx(270))


def test_rotation():
    model = LaunchModel(
        LaunchModelKind.ROTATED,
        9,
        9,
        540,
        radians(90),
    )

    assert model.predict(Point(30, 0)).as_tuple() == pytest.approx((0, 270))


def test_saturation_distance():
    model = LaunchModel(
        LaunchModelKind.SATURATING,
        9,
        9,
        540,
    )

    assert model.saturation_distance == 60


def test_linear_saturation_distance():
    model = LaunchModel(
        LaunchModelKind.LINEAR,
        9,
        9,
    )

    assert model.saturation_distance is None


@pytest.mark.parametrize(
    "kind",
    list(LaunchModelKind),
)
def test_model_recovery(kind):
    maximum_speed = (
        540
        if kind
        in (
            LaunchModelKind.SATURATING,
            LaunchModelKind.ROTATED,
        )
        else None
    )

    rotation = radians(2) if kind == LaunchModelKind.ROTATED else 0

    gain_y = 8 if kind == LaunchModelKind.AXIS else 9

    expected = LaunchModel(
        kind,
        9,
        gain_y,
        maximum_speed,
        rotation,
    )

    samples = make_samples(expected)

    result = fit_launch_model(samples, kind)

    assert result.rmse < 1e-6

    assert result.model.gain_x == pytest.approx(9)

    assert result.model.gain_y == pytest.approx(gain_y)

    assert result.model.rotation == pytest.approx(rotation)


@pytest.mark.parametrize(
    "kind",
    list(LaunchModelKind),
)
def test_inverse_roundtrip(kind):
    model = LaunchModel(
        kind,
        9,
        9,
        540
        if kind
        in (
            LaunchModelKind.SATURATING,
            LaunchModelKind.ROTATED,
        )
        else None,
        radians(2) if kind == LaunchModelKind.ROTATED else 0,
    )

    pullback = Point(25, 35)

    velocity = model.predict(pullback)

    recovered = model.inverse(velocity)

    assert recovered.as_tuple() == pytest.approx(pullback.as_tuple())


def test_unreachable_velocity():
    model = LaunchModel(
        LaunchModelKind.SATURATING,
        9,
        9,
        540,
    )

    with pytest.raises(ValueError):
        model.inverse(Point(600, 0))


def test_inverse_saturated_velocity():
    model = LaunchModel(
        LaunchModelKind.SATURATING,
        9,
        9,
        540,
    )

    result = model.inverse(Point(540, 0))

    assert result.as_tuple() == pytest.approx((60, 0))


def test_saturating_beats_linear():
    expected = LaunchModel(
        LaunchModelKind.SATURATING,
        9,
        9,
        540,
    )

    samples = make_samples(expected)

    linear = fit_launch_model(
        samples,
        LaunchModelKind.LINEAR,
    )

    saturated = fit_launch_model(
        samples,
        LaunchModelKind.SATURATING,
    )

    assert saturated.rmse < linear.rmse


def test_zero_prediction():
    model = LaunchModel(
        LaunchModelKind.ROTATED,
        9,
        9,
        540,
        radians(2),
    )

    assert model.predict(Point(0, 0)) == Point(0, 0)


def test_insufficient_samples():
    with pytest.raises(ValueError):
        fit_launch_model([])


def test_invalid_sample():
    with pytest.raises(ValueError):
        LaunchSample(
            Point(0, 0),
            Point(100, 100),
        )


def test_empty_rmse():
    model = LaunchModel(
        LaunchModelKind.LINEAR,
        9,
        9,
    )

    with pytest.raises(ValueError):
        velocity_rmse(model, [])


@pytest.mark.parametrize(
    "gain",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_gain(gain):
    with pytest.raises(ValueError):
        LaunchModel(
            LaunchModelKind.LINEAR,
            gain,
            9,
        )
