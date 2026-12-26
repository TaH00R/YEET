import cv2
import numpy as np
import pytest

from yeet.control.aim_correction import (
    TURNS,
    TurnedLaunchModel,
    aim_correction,
    aim_errors,
    trail_points,
    turn,
)
from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point

ANCHOR = Point(200.0, 600.0)
SCALE = 0.9
PLANNED = Projectile(Point(-40, -25), Point(320, 200), 233.0)


def flown(angle, count=40):
    velocity = turn(PLANNED.velocity, angle)
    time = np.linspace(0.3, 1.8, count)
    x = PLANNED.origin.x + velocity.x * time
    y = PLANNED.origin.y + velocity.y * time - 0.5 * PLANNED.gravity * time**2

    return np.column_stack((ANCHOR.x + x * SCALE, ANCHOR.y - y * SCALE))


def shots(*angles):
    return [
        {"aim_errors": aim_errors(flown(angle), ANCHOR, SCALE, PLANNED)}
        for angle in angles
    ]


@pytest.mark.parametrize("angle", [-1.0, 0.0, 0.75])
def test_error_is_smallest_at_the_real_launch_angle(angle):
    errors = aim_errors(flown(angle), ANCHOR, SCALE, PLANNED)

    assert TURNS[int(np.argmin(errors))] == angle
    assert min(errors) < 0.1


def test_stray_detections_do_not_move_the_estimate():
    points = np.vstack((flown(0.5), [[300, 580], [420, 300], [500, 590]]))
    errors = aim_errors(points, ANCHOR, SCALE, PLANNED)

    assert TURNS[int(np.argmin(errors))] == 0.5


def test_too_few_dots_give_no_measurement():
    assert aim_errors(flown(0.5, count=5), ANCHOR, SCALE, PLANNED) is None
    assert aim_errors(np.empty((0, 2)), ANCHOR, SCALE, PLANNED) is None


def test_flight_after_an_ability_is_ignored():
    points = flown(0.0)
    late = points[:, 0] > ANCHOR.x + SCALE * (PLANNED.origin.x + 320 * 1.2)
    points[late, 1] -= 25
    errors = aim_errors(points, ANCHOR, SCALE, PLANNED, until=1.2)

    assert TURNS[int(np.argmin(errors))] == 0.0


def test_correction_combines_the_shots_of_a_level():
    assert aim_correction([{"shots": shots(1.0, 1.0)}, {"shots": shots(1.0)}]) == 1.0


def test_unmeasured_level_is_not_corrected():
    assert aim_correction([]) == 0.0
    assert aim_correction([{"shots": [{"aim_errors": None}, {}]}]) == 0.0


def test_turned_model_rotates_the_launch():
    class Model:
        saturation_distance = 61.0

        def predict(self, pullback):
            return Point(300.0, 0.0)

    model = TurnedLaunchModel(Model(), 90.0)

    assert model.saturation_distance == 61.0
    assert model.predict(Point(1, 1)).as_tuple() == pytest.approx((0.0, 300.0))


def test_trail_dots_are_found():
    before = np.full((200, 300, 3), 120, dtype=np.uint8)
    after = before.copy()
    cv2.circle(after, (100, 80), 2, (245, 245, 245), -1)
    cv2.circle(after, (200, 120), 20, (245, 245, 245), -1)

    points = trail_points(before, after)

    assert points == pytest.approx(np.array([[100.0, 80.0]]), abs=0.6)
