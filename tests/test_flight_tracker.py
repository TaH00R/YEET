import cv2
import numpy as np
import pytest

from yeet.vision.flight_tracker import (
    BirdCandidate,
    TrackingFrame,
    detect_red_birds,
    track_flight,
)
from yeet.world.geometry import Point


def make_frames(
    gravity=230,
    missing=False,
    distractors=False,
):
    frames = []

    for index in range(1, 61):
        time = index / 30

        position = Point(
            100 + 250 * time,
            400 - 300 * time + 0.5 * gravity * time**2,
        )

        candidates = []

        if not missing or index % 5 != 0:
            candidates.append(BirdCandidate(position, 400))

        if distractors:
            candidates.append(
                BirdCandidate(
                    Point(50, 420),
                    400,
                )
            )

            candidates.append(
                BirdCandidate(
                    Point(300, 100),
                    200,
                )
            )

        frames.append(
            TrackingFrame(
                index,
                time,
                tuple(candidates),
            )
        )

    return frames


def test_detect_red_bird():
    image = np.zeros(
        (200, 300, 3),
        dtype=np.uint8,
    )

    cv2.circle(
        image,
        (100, 80),
        12,
        (0, 0, 255),
        -1,
    )

    candidates = detect_red_birds(image)

    assert len(candidates) == 1

    assert candidates[0].position.as_tuple() == (pytest.approx((100, 80)))


def test_detect_empty_image():
    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    assert detect_red_birds(image) == ()


def test_detect_nonred_object():
    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    cv2.circle(
        image,
        (50, 50),
        10,
        (0, 255, 0),
        -1,
    )

    assert detect_red_birds(image) == ()


def test_reject_small_object():
    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    cv2.circle(
        image,
        (50, 50),
        2,
        (0, 0, 255),
        -1,
    )

    assert detect_red_birds(image) == ()


def test_track_exact_flight():
    result = track_flight(
        make_frames(),
        Point(100, 400),
        0,
        230,
    )

    assert len(result.observations) >= 55
    assert result.rmse < 1e-8


def test_track_missing_frames():
    result = track_flight(
        make_frames(missing=True),
        Point(100, 400),
        0,
        230,
    )

    assert len(result.observations) >= 44
    assert result.rmse < 1e-8


def test_track_with_distractors():
    result = track_flight(
        make_frames(distractors=True),
        Point(100, 400),
        0,
        230,
    )

    assert len(result.observations) >= 55
    assert result.rmse < 1e-8


def test_track_duration():
    result = track_flight(
        make_frames(),
        Point(100, 400),
        0,
        230,
    )

    assert result.duration > 1.8


def test_track_coverage():
    result = track_flight(
        make_frames(),
        Point(100, 400),
        0,
        230,
    )

    assert result.coverage == pytest.approx(1)


def test_empty_frames():
    with pytest.raises(ValueError):
        track_flight(
            [],
            Point(100, 400),
            0,
            230,
        )


@pytest.mark.parametrize(
    "gravity",
    [0, -1, float("inf"), float("nan")],
)
def test_invalid_gravity(gravity):
    with pytest.raises(ValueError):
        track_flight(
            make_frames(),
            Point(100, 400),
            0,
            gravity,
        )


def test_stationary_objects():
    frames = [
        TrackingFrame(
            index,
            index / 30,
            (
                BirdCandidate(
                    Point(100, 400),
                    400,
                ),
            ),
        )
        for index in range(1, 61)
    ]

    with pytest.raises(ValueError):
        track_flight(
            frames,
            Point(100, 400),
            0,
            230,
        )
