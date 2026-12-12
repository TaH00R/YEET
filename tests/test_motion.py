import numpy as np
import pytest

from yeet.vision.motion import (
    analyze_motion,
    frame_difference,
    is_stable,
)


def test_identical_frames():
    frame = np.zeros((100, 100), dtype=np.uint8)

    motion = analyze_motion(frame, frame)

    assert motion.changed_pixels == 0
    assert motion.total_pixels == 10000
    assert motion.changed_ratio == 0.0
    assert motion.mean_difference == 0.0
    assert motion.maximum_difference == 0
    assert is_stable(motion)


def test_known_motion():
    previous = np.zeros((100, 100), dtype=np.uint8)
    current = previous.copy()

    current[20:30, 20:30] = 255

    motion = analyze_motion(previous, current)

    assert motion.changed_pixels == 100
    assert motion.total_pixels == 10000
    assert motion.changed_ratio == pytest.approx(0.01)
    assert motion.mean_difference == pytest.approx(2.55)
    assert motion.maximum_difference == 255

    assert not is_stable(motion)


def test_absolute_difference():
    previous = np.array([[200, 50]], dtype=np.uint8)
    current = np.array([[50, 200]], dtype=np.uint8)

    result = frame_difference(previous, current)

    np.testing.assert_array_equal(
        result,
        [[150, 150]],
    )


def test_pixel_threshold():
    previous = np.zeros((1, 3), dtype=np.uint8)

    current = np.array(
        [[14, 15, 16]],
        dtype=np.uint8,
    )

    motion = analyze_motion(
        previous,
        current,
        pixel_threshold=15,
    )

    assert motion.changed_pixels == 1
    assert motion.changed_ratio == pytest.approx(1 / 3)


def test_mismatched_frame_dimensions():
    previous = np.zeros((10, 10), dtype=np.uint8)
    current = np.zeros((20, 20), dtype=np.uint8)

    with pytest.raises(ValueError):
        frame_difference(previous, current)


@pytest.mark.parametrize("threshold", [-1, 256])
def test_invalid_threshold(threshold):
    frame = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError):
        analyze_motion(
            frame,
            frame,
            pixel_threshold=threshold,
        )
