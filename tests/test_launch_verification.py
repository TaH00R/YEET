import numpy as np
import pytest

from yeet.control.launch_verification import (
    LaunchVerifier,
)


@pytest.fixture
def frame():
    return np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )


def test_identical_frames(frame):
    verifier = LaunchVerifier()

    assert (
        verifier.changed_fraction(
            frame,
            frame.copy(),
            (30, 30, 20, 20),
        )
        == 0.0
    )


def test_unrelated_change(frame):
    verifier = LaunchVerifier()

    current = frame.copy()
    current[0, 0] = 255

    assert (
        verifier.changed_fraction(
            frame,
            current,
            (30, 30, 20, 20),
        )
        == 0.0
    )


def test_loaded_region_change(frame):
    verifier = LaunchVerifier()

    current = frame.copy()
    current[30:50, 30:50] = 255

    fraction = verifier.changed_fraction(
        frame,
        current,
        (30, 30, 20, 20),
    )

    assert fraction > 0.18


def test_small_pixel_difference(frame):
    verifier = LaunchVerifier()

    current = frame.copy()
    current[30:50, 30:50] = 5

    assert (
        verifier.changed_fraction(
            frame,
            current,
            (30, 30, 20, 20),
        )
        == 0.0
    )


def test_resolution_change(frame):
    verifier = LaunchVerifier()

    current = np.zeros(
        (200, 200, 3),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        verifier.changed_fraction(
            frame,
            current,
            (30, 30, 20, 20),
        )


def test_sustained_change(frame):
    verifier = LaunchVerifier()

    current = frame.copy()
    current[30:50, 30:50] = 255

    result = verifier.verify(
        reference=frame,
        capture=lambda: current,
        bbox=(30, 30, 20, 20),
    )

    assert result.changed
    assert result.observations == 2
