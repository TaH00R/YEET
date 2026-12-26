from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from yeet.control.attempts import AttemptDecision
from yeet.control.mastery import (
    fired_shots,
    latency_summary,
    reaches_target,
    same_opening,
    summarize_campaign,
    validate_opening,
    worker_decision,
)
from yeet.planning.contextual_memory import (
    SceneObject,
    SceneObjectKind,
    SceneState,
    encode_state,
)
from yeet.vision.outcome import OutcomeAction
from yeet.world.geometry import Point


def scene(x=100.0, bird="red"):
    return encode_state(
        SceneState(
            level_id="opening",
            loaded_bird=bird,
            available_birds=0,
            objects=(
                SceneObject(
                    kind=SceneObjectKind.PIG,
                    variant="pig",
                    position=Point(x, 40),
                    width=24,
                    height=24,
                ),
            ),
        )
    )


def terminal(stars, birds=4, opening=None):
    return {
        "executed": True,
        "settled": True,
        "bird_count": birds,
        "opening_scene": opening,
        "outcome_state": "victory",
        "worker_exit_code": 0,
        "worker_seconds": 12.0,
        "planning_ms": 100.0,
        "shot": {
            "distance": 60.0,
            "angle": 30.0,
        },
        "level_result": {
            "state": "victory",
            "complete": True,
            "terminal": True,
            "stars": stars,
            "score": 30000 + stars * 5000,
            "mastered": stars == 3,
            "action": ("advance" if stars == 3 else "retry"),
        },
    }


def playing():
    return {
        "executed": True,
        "settled": True,
        "bird_count": 4,
        "opening_scene": scene(),
        "outcome_state": "playing",
        "worker_exit_code": 0,
        "worker_seconds": 15.0,
        "shot": {
            "distance": 58.0,
            "angle": 35.0,
        },
        "post_shot": {
            "birds": 3,
            "pigs": 1,
            "ready_to_plan": True,
        },
        "shot_lifecycle": {
            "available_birds": 3,
            "launch_confirmed": True,
            "inventory_consistent": True,
            "ready_for_next_shot": True,
            "observed_birds": 3,
        },
    }


@pytest.fixture
def agent(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"

    monkeypatch.syspath_prepend(str(scripts))

    module = import_module("autoplay")

    args = SimpleNamespace(
        output=tmp_path / "campaign",
        seed_history=[],
        allow_unverified_seed=False,
        levels=2,
        max_attempts=3,
        max_shots=4,
    )

    instance = module.AutonomousAgent(args)

    instance.run_shot = Mock()
    instance.navigate = Mock()

    return instance


def test_identical_opening():
    assert same_opening(scene(), scene())


def test_opening_jitter():
    assert same_opening(scene(100), scene(103))


def test_different_opening():
    assert not same_opening(scene(100), scene(300))


def test_different_loaded_bird():
    assert not same_opening(
        scene(bird="red"),
        scene(bird="yellow"),
    )


def test_retry_guard():
    validate_opening(
        scene(103),
        {"same": scene(100)},
    )


def test_wrong_retry_level():
    with pytest.raises(
        RuntimeError,
        match="expected level",
    ):
        validate_opening(
            scene(300),
            {"same": scene(100)},
        )


def test_duplicate_level_after_navigation():
    with pytest.raises(
        RuntimeError,
        match="previous level",
    ):
        validate_opening(
            scene(103),
            {"different": scene(100)},
        )


def test_valid_next_level():
    validate_opening(
        scene(300),
        {"different": scene(100)},
    )


def test_valid_continuation():
    assert worker_decision(playing()) == (
        AttemptDecision.SHOOT,
        3,
    )


def test_previous_inventory_mismatch():
    assert worker_decision(
        playing(),
        expected_birds=3,
    ) == (
        AttemptDecision.STOP,
        None,
    )


def test_incorrect_consumption():
    report = playing()

    report["bird_count"] = 5

    assert worker_decision(report) == (
        AttemptDecision.STOP,
        None,
    )


@pytest.mark.parametrize(
    "key",
    [
        "launch_confirmed",
        "inventory_consistent",
        "ready_for_next_shot",
    ],
)
def test_unverified_lifecycle(key):
    report = playing()

    report["shot_lifecycle"][key] = False

    assert worker_decision(report) == (
        AttemptDecision.STOP,
        None,
    )


def test_inconsistent_observations():
    report = playing()

    report["post_shot"]["birds"] = 2

    assert worker_decision(report) == (
        AttemptDecision.STOP,
        None,
    )


def test_unknown_pig_count():
    report = playing()

    report["post_shot"]["pigs"] = None

    assert worker_decision(report) == (
        AttemptDecision.STOP,
        None,
    )


@pytest.mark.parametrize(
    ("stars", "expected"),
    [
        (1, AttemptDecision.RETRY),
        (2, AttemptDecision.RETRY),
        (3, AttemptDecision.MASTERED),
    ],
)
def test_terminal_decisions(stars, expected):
    assert worker_decision(
        terminal(stars),
    ) == (
        expected,
        None,
    )


def test_conflicting_terminal_state():
    report = terminal(3)

    report["outcome_state"] = "playing"

    assert worker_decision(report) == (
        AttemptDecision.STOP,
        None,
    )


def test_failed_worker():
    report = terminal(3)

    report["worker_exit_code"] = 1

    assert worker_decision(report) == (
        AttemptDecision.STOP,
        None,
    )


def test_latency_summary():
    assert latency_summary([1, 2, 3, 4, 5]) == {
        "samples": 5,
        "median": 3,
        "p95": 5,
    }


def test_empty_latency_summary():
    assert latency_summary([]) is None


def test_empty_campaign():
    metrics = summarize_campaign({})

    assert metrics["levels_mastered"] == 0
    assert metrics["shots_executed"] == 0
    assert metrics["seconds_per_shot"] is None


def test_complete_two_level_campaign(agent):
    agent.run_shot.side_effect = [
        playing(),
        terminal(2, birds=3),
        terminal(3, birds=4, opening=scene(102)),
        terminal(3, birds=5, opening=scene(300)),
    ]

    assert agent.run()

    assert agent.history["status"] == "completed"
    assert agent.history["metrics"]["levels_mastered"] == 2
    assert agent.history["metrics"]["shots_executed"] == 4

    calls = agent.run_shot.call_args_list

    assert calls[1].kwargs["expected_birds"] == 3
    assert calls[2].kwargs["expected_birds"] == 4
    assert calls[3].kwargs["expected_birds"] is None

    assert calls[2].args[3]
    assert calls[2].args[4]

    assert calls[3].args[3] == ()
    assert calls[3].args[4] == ()

    actions = [call.args[1] for call in agent.navigate.call_args_list]

    assert actions == [
        OutcomeAction.RETRY,
        OutcomeAction.ADVANCE,
    ]


def test_attempt_budget_exhausted(agent):
    agent.args.levels = 1

    agent.run_shot.side_effect = [
        terminal(2, opening=scene()),
        terminal(2, opening=scene()),
        terminal(2, opening=scene()),
    ]

    assert not agent.run()

    assert agent.history["status"] == "unresolved"

    assert agent.history["levels"][0]["status"] == "attempt_budget_exhausted"

    assert agent.navigate.call_count == 2

    assert all(
        call.args[1] is OutcomeAction.RETRY for call in agent.navigate.call_args_list
    )


def test_failed_progression(agent):
    agent.run_shot.side_effect = [
        terminal(3, opening=scene(100)),
        terminal(3, opening=scene(101)),
    ]

    assert not agent.run()

    assert agent.history["metrics"]["levels_mastered"] == 1

    assert agent.history["levels"][1]["status"] == "unresolved"

    assert agent.history["levels"][1]["attempts"][0]["result"] is None


def test_invalid_continuation_blocks_next_shot(agent):
    report = playing()

    report["shot_lifecycle"]["launch_confirmed"] = False

    agent.run_shot.return_value = report

    assert not agent.run()

    agent.run_shot.assert_called_once()
    agent.navigate.assert_not_called()


def test_last_requested_level_does_not_advance(agent):
    agent.args.levels = 1

    agent.run_shot.return_value = terminal(
        3,
        opening=scene(),
    )

    assert agent.run()

    agent.navigate.assert_not_called()


def resumed(agent, module_args):
    args = SimpleNamespace(**{**vars(agent.args), "resume": True, **module_args})
    instance = type(agent)(args)
    instance.run_shot = Mock()
    instance.navigate = Mock()

    return instance


def test_target_stars_advance_without_mastery(agent):
    agent.target_stars = 2
    agent.run_shot.side_effect = [
        terminal(1, opening=scene()),
        terminal(2, opening=scene()),
        terminal(3, opening=scene(300)),
    ]

    assert agent.run()

    assert [level["status"] for level in agent.history["levels"]] == [
        "completed",
        "mastered",
    ]
    assert agent.history["metrics"]["levels_mastered"] == 1
    assert agent.history["metrics"]["levels_completed"] == 2


def test_resume_continues_level_with_its_history(agent):
    agent.run_shot.side_effect = [
        terminal(2, opening=scene()),
        KeyboardInterrupt,
    ]

    with pytest.raises(KeyboardInterrupt):
        agent.run()

    agent.interrupt()

    second = resumed(agent, {"max_attempts": 1})
    second.run_shot.side_effect = [
        terminal(3, opening=scene(101)),
        terminal(3, opening=scene(300)),
    ]

    assert second.run()

    first_call = second.run_shot.call_args_list[0]

    assert first_call.args[:2] == (1, 3)
    assert first_call.args[3] == ((60.0, 30.0),)
    assert len(first_call.args[4]) == 1

    statuses = [a["status"] for a in second.history["levels"][0]["attempts"]]

    assert statuses == ["retry", "interrupted", "mastered"]


def test_resume_skips_completed_levels(agent):
    agent.run_shot.side_effect = [
        terminal(3, opening=scene()),
        {"worker_error": True, "worker_exit_code": 1},
    ]

    assert not agent.run()

    second = resumed(agent, {})
    second.run_shot.return_value = terminal(3, opening=scene(300))

    assert second.run()
    second.run_shot.assert_called_once()
    assert second.run_shot.call_args.args[0] == 2


def test_resume_rejects_a_different_level(agent):
    agent.args.levels = 1
    agent.args.max_attempts = 1
    agent.run_shot.return_value = terminal(1, opening=scene())

    assert not agent.run()

    second = resumed(agent, {})
    second.run_shot.return_value = terminal(3, opening=scene(300))

    assert not second.run()
    assert second.history["levels"][0]["status"] == "unresolved"


@pytest.mark.parametrize("stars", [None, 0, 1])
def test_target_not_reached(stars):
    result = {"state": "victory", "complete": True, "stars": stars}

    assert not reaches_target(result, 2)


def test_defeat_never_reaches_target():
    assert not reaches_target({"state": "defeat", "complete": True, "stars": 3}, 1)


def refused(**changes):
    return {
        "executed": False,
        "launch_started": False,
        "worker_error": True,
        "worker_exit_code": 1,
        "worker_failure": "RuntimeError: Initial bird inventory remains uncertain",
        **changes,
    }


def test_refusal_before_launch_is_retried(agent):
    agent.args.levels = 1
    agent.run_shot.side_effect = [refused(), terminal(3, opening=scene())]

    assert agent.run()
    assert agent.run_shot.call_args.kwargs["retry"] == 1
    assert agent.history["metrics"]["shots_executed"] == 1


def test_refusals_are_bounded(agent):
    agent.args.levels = 1
    agent.run_shot.return_value = refused()

    assert not agent.run()
    assert agent.run_shot.call_count == 3


@pytest.mark.parametrize(
    "report",
    [
        refused(launch_started=True),
        refused(executed=True),
        refused(worker_failure="RuntimeError: Angry Birds window is not focused"),
        {"worker_error": True},
    ],
)
def test_uncertain_launch_is_never_retried(agent, report):
    agent.args.levels = 1
    agent.run_shot.return_value = report

    assert not agent.run()
    agent.run_shot.assert_called_once()


def scored(pigs, distance, angle, report):
    return {
        **report,
        "pig_count": pigs,
        "shot": {"distance": distance, "angle": angle},
    }


def test_next_attempt_replays_the_shots_that_eliminated_pigs(agent):
    agent.args.levels = 1
    agent.args.max_attempts = 2
    level = {
        "index": 1,
        "status": "running",
        "attempts": [
            {
                "status": "retry",
                "result": {"state": "defeat", "complete": True},
                "shots": [
                    scored(2, 49, 63, {"executed": True}),
                    scored(1, 63, 23, {"executed": True}),
                ],
            }
        ],
        "best_score": None,
        "best_stars": 0,
        "opening_scene": None,
        "initial_birds": None,
    }
    agent.run_shot.side_effect = [terminal(3, opening=scene())]

    agent.run_attempt(1, 2, level)

    call = agent.run_shot.call_args

    assert call.kwargs["replay"].parameters == (49, 63)
    assert call.args[3] == ()


def test_unattended_campaign_restarts_after_an_unconfirmed_attempt(agent):
    agent.args.levels = 1
    agent.unattended = True
    agent.restart_level = Mock()
    agent.run_shot.side_effect = [
        {"worker_error": True, "executed": True, "launch_started": True},
        terminal(3, opening=scene()),
    ]

    assert agent.run()

    agent.restart_level.assert_called_once()
    assert len(agent.history["levels"][0]["attempts"]) == 2


def test_unattended_campaign_stops_when_focus_is_lost(agent):
    agent.unattended = True
    agent.restart_level = Mock()
    agent.run_shot.return_value = refused(
        worker_failure="RuntimeError: Angry Birds window is not focused"
    )

    assert not agent.run()
    agent.restart_level.assert_not_called()


def test_unattended_campaign_skips_an_exhausted_level(agent):
    agent.unattended = True
    agent.args.max_attempts = 1
    agent.skip_level = Mock(return_value=True)
    lost = terminal(1, opening=scene(100))
    lost["outcome_state"] = "defeat"
    lost["level_result"] = {
        **lost["level_result"],
        "state": "defeat",
        "stars": None,
        "score": None,
    }
    agent.run_shot.side_effect = [
        lost,
        terminal(3, opening=scene(400)),
    ]

    assert agent.run()

    assert [level["status"] for level in agent.history["levels"]] == [
        "skipped",
        "mastered",
    ]
    agent.navigate.assert_not_called()


def test_unattended_recoveries_are_bounded(agent):
    agent.unattended = True
    agent.args.max_attempts = 10
    agent.restart_level = Mock()
    agent.run_shot.return_value = {"worker_error": True, "launch_started": True}

    assert not agent.run()
    assert agent.restart_level.call_count == 3


def test_only_executed_shots_count_as_fired():
    fired = {
        "executed": True,
        "bird_count": 3,
        "shot": {"distance": 84.4, "angle": 17.8},
    }

    assert fired_shots({"shots": [fired, {**fired, "executed": False}]}) == (
        (84.4, 17.8),
    )


def test_exhausted_level_that_was_won_is_not_reported_as_skipped(agent):
    agent.args.levels = 1
    agent.unattended = True
    agent.args.max_attempts = 1
    agent.skip_level = Mock(return_value=True)
    agent.run_shot.side_effect = [terminal(1, opening=scene())]

    assert agent.run()
    assert agent.history["levels"][0]["status"] == "won"
    assert agent.history["metrics"]["levels_won"] == 1


def test_unconfirmed_attempts_do_not_use_up_the_budget(agent):
    agent.args.levels = 1
    agent.args.max_attempts = 1
    agent.unattended = True
    agent.restart_level = Mock()
    unconfirmed = {"worker_error": True, "executed": True, "launch_started": True}
    agent.run_shot.side_effect = [
        unconfirmed,
        unconfirmed,
        terminal(3, opening=scene()),
    ]

    assert agent.run()
    assert agent.restart_level.call_count == 2


def structure(count, matching=0):
    return encode_state(
        SceneState(
            level_id="opening",
            loaded_bird="red",
            available_birds=0,
            objects=(
                SceneObject(SceneObjectKind.PIG, "pig", Point(100, 40), 24, 24),
                *(
                    SceneObject(
                        SceneObjectKind.BLOCK,
                        "block",
                        Point(
                            400 + 60 * index + (0 if index < matching else 1500),
                            40,
                        ),
                        20,
                        40,
                    )
                    for index in range(count)
                ),
            ),
        )
    )


def test_opening_tolerates_blocks_split_differently():
    assert same_opening(structure(10, 10), structure(10, 6))


def test_opening_with_an_unrelated_structure_is_rejected():
    assert not same_opening(structure(10, 10), structure(10, 1))


def test_unconfirmed_shot_does_not_set_the_expected_bird_count(agent):
    agent.args.levels = 1
    agent.unattended = True
    agent.restart_level = Mock()
    miscounted = {
        "worker_error": True,
        "executed": True,
        "launch_started": True,
        "bird_count": 1,
        "opening_scene": scene(),
    }
    agent.run_shot.side_effect = [miscounted, terminal(3, opening=scene())]

    assert agent.run()

    assert agent.run_shot.call_args.kwargs["expected_birds"] is None
    assert (
        agent.history["levels"][0]["initial_birds"]
        == (agent.history["levels"][0]["attempts"][1]["shots"][0]["bird_count"])
    )


@pytest.mark.parametrize(
    ("result", "expected"),
    [(None, None), ({"state": "defeat", "complete": True}, 4)],
)
def test_resumed_level_keeps_only_a_validated_bird_count(agent, result, expected):
    agent.history["levels"] = [
        {
            "index": 1,
            "status": "running",
            "attempts": [{"status": "stop", "result": result, "shots": []}],
            "initial_birds": 4,
        }
    ]

    assert agent.open_level(1)["initial_birds"] == expected
