import subprocess
from dataclasses import replace
from unittest.mock import call, patch

import pytest

from yeet.capture.window import GameWindow
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
    Point,
)
from yeet.control.mouse import MouseController


@pytest.fixture
def game_window():
    return GameWindow(
        address="0x123456",
        title="Angry Birds",
        x=50,
        y=10,
        width=1380,
        height=790,
        monitor=0,
        xwayland=True,
    )


@pytest.fixture
def mapper(game_window):
    return CoordinateMapper(
        window=game_window,
        frame_width=1840,
        frame_height=1053,
        calibration=InputCalibration(2.0, 2.0),
    )


@pytest.fixture
def mouse(mapper):
    return MouseController(mapper)


def test_move(mouse):
    with (
        patch.object(mouse, "_ensure_focused"),
        patch.object(mouse, "_run") as command,
    ):
        mouse.move(Point(84, 76))

    command.assert_called_once_with(
        "mousemove",
        "--absolute",
        "-x",
        "56",
        "-y",
        "34",
    )


def test_move_outside_image(mouse):
    with (
        patch.object(mouse, "_run") as command,
        pytest.raises(ValueError),
    ):
        mouse.move(Point(-1, 100))

    command.assert_not_called()


def test_run_command(mouse):
    with patch("yeet.control.mouse.subprocess.run") as command:
        mouse._run("click", "0x40")

    command.assert_called_once_with(
        ["ydotool", "click", "0x40"],
        capture_output=True,
        check=True,
        timeout=5,
    )


def test_focus_valid(mouse, game_window):
    with (
        patch(
            "yeet.control.mouse.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.control.mouse.find_game_window",
            return_value=game_window,
        ),
    ):
        mouse._ensure_focused()


def test_focus_lost(mouse):
    with (
        patch(
            "yeet.control.mouse.is_game_focused",
            return_value=False,
        ),
        pytest.raises(RuntimeError, match="not focused"),
    ):
        mouse._ensure_focused()


def test_geometry_changed(mouse, game_window):
    changed = replace(game_window, x=100)

    with (
        patch(
            "yeet.control.mouse.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.control.mouse.find_game_window",
            return_value=changed,
        ),
        pytest.raises(RuntimeError, match="geometry has changed"),
    ):
        mouse._ensure_focused()


def test_window_replaced(mouse, game_window):
    changed = replace(game_window, address="0x999999")

    with (
        patch(
            "yeet.control.mouse.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.control.mouse.find_game_window",
            return_value=changed,
        ),
        pytest.raises(RuntimeError),
    ):
        mouse._ensure_focused()


def test_cursor_position(mouse):
    response = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="434, 570\n",
    )

    with patch(
        "yeet.control.mouse.subprocess.run",
        return_value=response,
    ):
        position = mouse.cursor_position()

    assert position == Point(434, 570)


def test_press(mouse):
    with (
        patch.object(mouse, "_ensure_focused"),
        patch.object(mouse, "_run") as command,
    ):
        mouse.press()

    command.assert_called_once_with("click", "0x40")


def test_release(mouse):
    with (
        patch.object(mouse, "_ensure_focused") as focus,
        patch.object(mouse, "_run") as command,
    ):
        mouse.release()

    focus.assert_not_called()
    command.assert_called_once_with("click", "0x80")


def test_click(mouse):
    point = Point(100, 200)

    with (
        patch.object(mouse, "_ensure_focused"),
        patch.object(mouse, "_run") as command,
        patch("yeet.control.mouse.time.sleep") as sleep,
    ):
        mouse.click(point)

    x, y = mouse.mapper.device_position(point)

    assert command.call_args_list == [
        call("mousemove", "--absolute", "-x", str(x), "-y", str(y)),
        call("click", "0x40"),
        call("click", "0x80"),
    ]

    assert sleep.call_args_list == [
        call(0.1),
        call(0.3),
    ]


def test_click_releases_after_failure(mouse):
    with (
        patch.object(mouse, "move"),
        patch.object(
            mouse,
            "press",
            side_effect=RuntimeError("Press failed"),
        ),
        patch.object(mouse, "release") as release,
        patch("yeet.control.mouse.time.sleep"),
        pytest.raises(RuntimeError, match="Press failed"),
    ):
        mouse.click(Point(100, 200))

    release.assert_called_once()


def test_drag_interpolation(mouse):
    start = Point(100, 200)
    end = Point(200, 400)

    with (
        patch.object(mouse, "move") as move,
        patch.object(mouse, "press") as press,
        patch.object(mouse, "release") as release,
        patch("yeet.control.mouse.time.sleep"),
    ):
        mouse.drag(start, end, steps=4)

    assert move.call_args_list == [
        call(Point(100, 200)),
        call(Point(125, 250)),
        call(Point(150, 300)),
        call(Point(175, 350)),
        call(Point(200, 400)),
    ]

    press.assert_called_once()
    release.assert_called_once()


def test_drag_releases_after_failure(mouse):
    with (
        patch.object(
            mouse,
            "move",
            side_effect=[None, RuntimeError("Movement failed")],
        ),
        patch.object(mouse, "press"),
        patch.object(mouse, "release") as release,
        patch("yeet.control.mouse.time.sleep"),
        pytest.raises(RuntimeError, match="Movement failed"),
    ):
        mouse.drag(Point(100, 200), Point(200, 400))

    release.assert_called_once()


def test_drag_invalid_endpoint(mouse):
    with (
        patch.object(mouse, "move") as move,
        patch.object(mouse, "press") as press,
        pytest.raises(ValueError),
    ):
        mouse.drag(Point(100, 200), Point(-1, 400))

    move.assert_not_called()
    press.assert_not_called()


@pytest.mark.parametrize(
    "hold",
    [-1, float("inf"), float("nan")],
)
def test_invalid_click_hold(mouse, hold):
    with pytest.raises(ValueError):
        mouse.click(Point(100, 200), hold=hold)


@pytest.mark.parametrize(
    "duration",
    [0, -1, float("inf"), float("nan")],
)
def test_invalid_drag_duration(mouse, duration):
    with pytest.raises(ValueError):
        mouse.drag(
            Point(100, 200),
            Point(200, 400),
            duration=duration,
        )


@pytest.mark.parametrize("steps", [0, -1])
def test_invalid_drag_steps(mouse, steps):
    with pytest.raises(ValueError):
        mouse.drag(
            Point(100, 200),
            Point(200, 400),
            steps=steps,
        )


@pytest.mark.parametrize(
    "hold",
    [-1, float("inf"), float("nan")],
)
def test_invalid_drag_hold(mouse, hold):
    with pytest.raises(ValueError):
        mouse.drag(
            Point(100, 200),
            Point(200, 400),
            hold=hold,
        )


@pytest.mark.parametrize(
    "vertical,horizontal",
    [(-1, 0), (1, 0), (0, 1), (0, -1), (3, -2)],
)
def test_scroll(mouse, vertical, horizontal):
    with (
        patch.object(mouse, "_ensure_focused") as focus,
        patch.object(mouse, "_run") as command,
    ):
        mouse.scroll(vertical=vertical, horizontal=horizontal)

    focus.assert_called_once()

    command.assert_called_once_with(
        "mousemove",
        "--wheel",
        "-x",
        str(horizontal),
        "-y",
        str(vertical),
    )


def test_scroll_zero(mouse):
    with (
        patch.object(mouse, "_ensure_focused") as focus,
        patch.object(mouse, "_run") as command,
    ):
        mouse.scroll()

    focus.assert_not_called()
    command.assert_not_called()


@pytest.mark.parametrize(
    "vertical,horizontal",
    [(1.5, 0), (0, 1.5), ("1", 0), (0, None), (True, 0)],
)
def test_scroll_invalid(mouse, vertical, horizontal):
    with (
        patch.object(mouse, "_run") as command,
        pytest.raises(TypeError),
    ):
        mouse.scroll(vertical=vertical, horizontal=horizontal)

    command.assert_not_called()


def test_scroll_focus_lost(mouse):
    with (
        patch.object(
            mouse,
            "_ensure_focused",
            side_effect=RuntimeError("Focus lost"),
        ),
        patch.object(mouse, "_run") as command,
        pytest.raises(RuntimeError, match="Focus lost"),
    ):
        mouse.scroll(vertical=-1)

    command.assert_not_called()
