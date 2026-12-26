import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import play_level
from autoplay import worker_failure
from play_level import (
    capture_matching_scene,
    capture_planned_scene,
    refresh_settled_scene,
    resolve_interrupted_outcome,
)

from yeet.control.session import GameSession
from yeet.vision.state import GameState


def resolve(*states):
    observe = Mock(side_effect=[SimpleNamespace(state=state) for state in states])
    session = GameSession(Mock(), Mock(), Mock())

    return resolve_interrupted_outcome(session, observe, 5)


@pytest.mark.parametrize("terminal", [GameState.VICTORY, GameState.DEFEAT])
def test_unknown_animation_resolves_to_result(terminal):
    assert resolve(GameState.UNKNOWN, terminal).state is terminal


def test_active_gameplay_is_not_an_outcome():
    assert resolve(GameState.UNKNOWN, GameState.PLAYING) is None


def test_worker_failure_reports_final_line():
    assert worker_failure("Traceback\n  file\nRuntimeError: lost focus\n") == (
        "RuntimeError: lost focus"
    )


@pytest.mark.parametrize("stderr", [None, "", " \n"])
def test_worker_failure_without_output(stderr):
    assert worker_failure(stderr) is None


SCENE = np.full((60, 80, 3), 120, dtype=np.uint8)
OVERLAY = np.zeros_like(SCENE)


def matching(frames, states):
    game = Mock()
    game.capture.side_effect = frames
    game.detector.detect.side_effect = [SimpleNamespace(state=item) for item in states]

    return capture_matching_scene(game, SCENE, attempts=len(frames), interval=0)


def test_transient_overlay_does_not_break_observation():
    states = [GameState.PLAYING, GameState.UNKNOWN, GameState.PLAYING]

    assert matching([OVERLAY, OVERLAY, SCENE], states) is SCENE


def test_persistent_scene_change_is_rejected():
    assert matching([OVERLAY] * 3, [GameState.PLAYING] * 3) is None


def test_terminal_result_stops_scene_matching():
    assert matching([SCENE, SCENE], [GameState.VICTORY, GameState.PLAYING]) is None


@pytest.mark.parametrize("match", [None, SCENE])
def test_launch_requires_the_planned_scene(monkeypatch, match):
    checks = Mock()
    monkeypatch.setattr(play_level, "verify_window", checks)
    monkeypatch.setattr(play_level, "capture_matching_scene", lambda *_: match)

    if match is None:
        with pytest.raises(RuntimeError, match="Scene changed after planning"):
            capture_planned_scene(Mock(), "window", SCENE)
        return

    assert capture_planned_scene(Mock(), "window", SCENE) is SCENE
    assert checks.call_count == 2


def test_focus_lost_while_waiting_blocks_launch(monkeypatch):
    monkeypatch.setattr(
        play_level,
        "verify_window",
        Mock(side_effect=[None, RuntimeError("lost focus")]),
    )
    monkeypatch.setattr(play_level, "capture_matching_scene", lambda *_: SCENE)

    with pytest.raises(RuntimeError, match="lost focus"):
        capture_planned_scene(Mock(), "window", SCENE)


def refresh(state, refreshes):
    game = Mock()
    game.detect_state.return_value = SimpleNamespace(state=state)
    prepare = Mock(return_value=("frame", "state"))

    return refresh_settled_scene(game, prepare, refreshes), prepare


def test_scene_that_kept_moving_is_observed_again():
    result, prepare = refresh(GameState.PLAYING, 0)

    assert result == ("frame", "state")
    prepare.assert_called_once()


@pytest.mark.parametrize(
    ("state", "refreshes"),
    [
        (GameState.PLAYING, play_level.POST_SHOT_REFRESHES),
        (GameState.VICTORY, 0),
        (GameState.DEFEAT, 0),
        (GameState.TRANSITION, 0),
    ],
)
def test_scene_is_not_observed_again_without_reason(state, refreshes):
    result, prepare = refresh(state, refreshes)

    assert result is None
    prepare.assert_not_called()
