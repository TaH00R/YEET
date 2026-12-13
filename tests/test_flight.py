import numpy as np
import pytest

from yeet.capture.flight import record_flight


class FakeClock:
    def __init__(self):
        self.now = 0

    def clock(self):
        return self.now

    def sleep(self, duration):
        self.now += round(duration * 1e9)

    def capture(self):
        self.now += 10_000_000

        return np.zeros(
            (10, 20, 3),
            dtype=np.uint8,
        )


def test_recording():
    clock = FakeClock()

    recording = record_flight(
        clock.capture,
        duration=1,
        max_fps=10,
        clock=clock.clock,
        sleeper=clock.sleep,
    )

    assert len(recording.frames) == 10
    assert recording.duration == pytest.approx(0.9)
    assert recording.fps == pytest.approx(10)


def test_frame_indices():
    clock = FakeClock()

    recording = record_flight(
        clock.capture,
        1,
        10,
        clock.clock,
        clock.sleep,
    )

    assert [frame.index for frame in recording.frames] == (list(range(10)))


def test_capture_timestamp():
    clock = FakeClock()

    recording = record_flight(
        clock.capture,
        1,
        10,
        clock.clock,
        clock.sleep,
    )

    assert recording.frames[0].timestamp_ns == 5_000_000
    assert recording.frames[0].capture_duration_ms == 10


def test_relative_timestamps():
    clock = FakeClock()

    recording = record_flight(
        clock.capture,
        1,
        10,
        clock.clock,
        clock.sleep,
    )

    assert recording.timestamps() == pytest.approx(
        tuple(index / 10 for index in range(10))
    )


def test_memory_usage():
    clock = FakeClock()

    recording = record_flight(
        clock.capture,
        1,
        10,
        clock.clock,
        clock.sleep,
    )

    assert recording.memory_bytes == 10 * 10 * 20 * 3


def test_frame_immutability():
    clock = FakeClock()

    recording = record_flight(
        clock.capture,
        1,
        10,
        clock.clock,
        clock.sleep,
    )

    assert not recording.frames[0].image.flags.writeable


def test_slow_capture():
    clock = FakeClock()

    recording = record_flight(
        clock.capture,
        1,
        200,
        clock.clock,
        clock.sleep,
    )

    assert len(recording.frames) == 100
    assert recording.fps == pytest.approx(100)


def test_changed_dimensions():
    clock = FakeClock()
    count = 0

    def capture():
        nonlocal count

        count += 1
        clock.now += 10_000_000

        return np.zeros(
            (10, 20 + count, 3),
            dtype=np.uint8,
        )

    with pytest.raises(RuntimeError):
        record_flight(
            capture,
            1,
            10,
            clock.clock,
            clock.sleep,
        )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
        np.zeros((0, 10, 3), dtype=np.uint8),
    ],
)
def test_invalid_image(image):
    clock = FakeClock()

    with pytest.raises(ValueError):
        record_flight(
            lambda: image,
            1,
            10,
            clock.clock,
            clock.sleep,
        )


@pytest.mark.parametrize(
    "duration",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_duration(duration):
    clock = FakeClock()

    with pytest.raises(ValueError):
        record_flight(
            clock.capture,
            duration,
        )


@pytest.mark.parametrize(
    "fps",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_fps(fps):
    clock = FakeClock()

    with pytest.raises(ValueError):
        record_flight(
            clock.capture,
            1,
            fps,
        )
