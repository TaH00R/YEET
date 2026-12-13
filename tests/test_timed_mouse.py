from unittest.mock import Mock, patch

import pytest

from yeet.control.timed_mouse import (
    ReleaseEvent,
    TimedMouseController,
)


def test_release_midpoint():
    event = ReleaseEvent(100, 200)

    assert event.timestamp_ns == 150


def test_release_duration():
    event = ReleaseEvent(0, 10_000_000)

    assert event.duration_ms == 10


def test_release_uncertainty():
    event = ReleaseEvent(0, 10_000_000)

    assert event.uncertainty_ms == 5


def test_zero_duration():
    event = ReleaseEvent(100, 100)

    assert event.duration_ms == 0
    assert event.uncertainty_ms == 0


@pytest.mark.parametrize(
    ("started", "completed"),
    [
        (-1, 100),
        (100, 99),
    ],
)
def test_invalid_interval(started, completed):
    with pytest.raises(ValueError):
        ReleaseEvent(started, completed)


def test_initial_release_state():
    mouse = TimedMouseController(Mock())

    assert mouse.last_release is None


def test_timed_release():
    mouse = TimedMouseController(Mock())

    with (
        patch.object(mouse, "_run") as command,
        patch(
            "yeet.control.timed_mouse.perf_counter_ns",
            side_effect=[100, 300],
        ),
    ):
        mouse.release()

    command.assert_called_once_with("click", "0x80")

    assert mouse.last_release == ReleaseEvent(100, 300)


def test_failed_release():
    mouse = TimedMouseController(Mock())

    mouse.last_release = ReleaseEvent(100, 200)

    with (
        patch.object(
            mouse,
            "_run",
            side_effect=RuntimeError("Release failed"),
        ),
        pytest.raises(RuntimeError, match="Release failed"),
    ):
        mouse.release()

    assert mouse.last_release is None


def test_consecutive_releases():
    mouse = TimedMouseController(Mock())

    with (
        patch.object(mouse, "_run"),
        patch(
            "yeet.control.timed_mouse.perf_counter_ns",
            side_effect=[100, 200, 300, 400],
        ),
    ):
        mouse.release()

        assert mouse.last_release.timestamp_ns == 150

        mouse.release()

        assert mouse.last_release.timestamp_ns == 350
