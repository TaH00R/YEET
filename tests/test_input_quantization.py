from math import atan2, cos, degrees, hypot, radians, sin

import pytest

from yeet.capture.window import GameWindow
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
    PullbackDelivery,
)
from yeet.control.coordinates import Point as ImagePoint
from yeet.physics.input_quantization import (
    DeliveredLaunchModel,
    DeliveredPositionModel,
)
from yeet.physics.launch_model import LaunchModel, LaunchModelKind
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.planning.trajectory_identity import TrajectoryMemory
from yeet.world.geometry import Point

SCALE = 0.82

MODEL = LaunchModel(LaunchModelKind.ROTATED, 8.8847, 8.8847, 541.97, 0.0162)

POSITION = LaunchPositionModel((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), 61.0)

MEASURED = (
    (674.05, 49.2, 63.4, 0.982, -0.33),
    (674.05, 49.0, 63.2, 0.986, -0.15),
    (674.05, 49.0, 60.0, 1.017, -0.57),
    (673.05, 46.8, 59.8, 0.986, 1.65),
    (673.05, 45.0, 60.0, 0.961, -0.44),
    (673.05, 53.0, 55.6, 0.965, 1.35),
    (673.05, 57.0, 43.6, 1.006, 0.89),
    (673.05, 47.4, 16.4, 0.981, 2.00),
)


def delivery(anchor_y=674.05):
    mapper = CoordinateMapper(
        window=GameWindow(
            address="0x1",
            title="Angry Birds",
            x=50,
            y=10,
            width=1380,
            height=790,
            monitor=0,
            xwayland=True,
        ),
        frame_width=1840,
        frame_height=1053,
        calibration=InputCalibration(2.0, 2.0),
    )

    return PullbackDelivery(mapper, ImagePoint(474.0, anchor_y), SCALE)


def pullback(distance, angle):
    return Point(
        distance * cos(radians(angle)),
        distance * sin(radians(angle)),
    )


def test_delivery_is_idempotent():
    deliver = delivery()
    reached = deliver(pullback(49.2, 63.4))
    again = deliver(reached)

    assert again.x == pytest.approx(reached.x)
    assert again.y == pytest.approx(reached.y)


def test_delivery_matches_executed_mouse_position():
    deliver = delivery()
    wanted = pullback(49.2, 63.4)
    reached = deliver(wanted)

    def device(point):
        return deliver.mapper.device_position(
            ImagePoint(
                deliver.anchor.x - point.x * SCALE,
                deliver.anchor.y + point.y * SCALE,
            )
        )

    assert device(reached) == device(wanted)


def test_delivery_explains_recorded_launch_errors():
    commanded = []
    delivered = []

    for anchor_y, distance, angle, speed_ratio, angle_error in MEASURED:
        wanted = MODEL.predict(pullback(distance, angle))
        model = DeliveredLaunchModel(MODEL, delivery(anchor_y))
        reached = model.predict(pullback(distance, angle))

        speed = hypot(wanted.x, wanted.y) * speed_ratio
        heading = atan2(wanted.y, wanted.x) + radians(angle_error)
        actual = Point(speed * cos(heading), speed * sin(heading))

        commanded.append(wanted.distance_to(actual))
        delivered.append(reached.distance_to(actual))

    assert sum(delivered) < 0.5 * sum(commanded)


def test_retry_memory_recognizes_identical_delivered_shots():
    deliver = delivery()
    first = (49.2, 63.4)
    x, y = deliver(pullback(*first)).as_tuple()
    second = (hypot(x, y), degrees(atan2(y, x)))

    memory = TrajectoryMemory(
        DeliveredLaunchModel(MODEL, deliver),
        DeliveredPositionModel(POSITION, deliver),
        (first,),
    )

    assert memory.contains(*second)


def test_invalid_delivery_scale_rejected():
    with pytest.raises(ValueError):
        PullbackDelivery(delivery().mapper, ImagePoint(0, 0), 0)
