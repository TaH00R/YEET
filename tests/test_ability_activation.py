from dataclasses import replace

import pytest

from yeet.control.ability_activation import (
    ActivationDecision,
    ActivationGate,
    ActivationIntent,
    ActivationObservation,
    ActivationPolicyConfig,
)
from yeet.control.timed_mouse import ReleaseEvent
from yeet.world.abilities import AbilityState, BirdAbility
from yeet.world.state import WorldPhase

RELEASE = ReleaseEvent(
    started_ns=1_000_000_000,
    completed_ns=1_002_000_000,
)

INTENT = ActivationIntent(
    shot_id="shot-0001",
    bird_id=1,
    ability=BirdAbility.ACCELERATE,
    activation_time=0.5,
    latest_activation_time=0.8,
)


def timestamp(elapsed):
    return RELEASE.timestamp_ns + round(elapsed * 1e9)


def observation(elapsed, **kwargs):
    value = ActivationObservation(
        shot_id="shot-0001",
        bird_id=1,
        captured_ns=timestamp(elapsed),
        phase=WorldPhase.PLAYING,
        ability_state=AbilityState.READY,
        focused=True,
        flight_confirmed=True,
    )

    return replace(value, **kwargs)


def test_wait_before_activation():
    gate = ActivationGate(INTENT, RELEASE)

    result = gate.poll(
        timestamp(0.2),
        observation(0.2),
    )

    assert result.decision == ActivationDecision.WAIT


def test_activation_at_planned_time():
    gate = ActivationGate(INTENT, RELEASE)

    result = gate.poll(
        timestamp(0.5),
        observation(0.5),
    )

    assert result.decision == ActivationDecision.WOULD_ACTIVATE
    assert result.timing_error_ms == pytest.approx(0.0)


def test_activation_consumed_once():
    gate = ActivationGate(INTENT, RELEASE)

    now = timestamp(0.5)
    current = observation(0.5)

    first = gate.poll(now, current)
    second = gate.poll(now, current)

    assert first.decision == ActivationDecision.WOULD_ACTIVATE
    assert second.decision == ActivationDecision.CONSUMED


def test_late_activation_rejected():
    gate = ActivationGate(INTENT, RELEASE)

    result = gate.poll(
        timestamp(0.6),
        observation(0.6),
    )

    assert result.decision == ActivationDecision.CANCELLED
    assert result.reason == "activation_window_expired"


def test_cancelled_activation_cannot_resume():
    gate = ActivationGate(INTENT, RELEASE)

    gate.poll(
        timestamp(0.2),
        observation(0.2, focused=False),
    )

    result = gate.poll(
        timestamp(0.5),
        observation(0.5),
    )

    assert result.decision == ActivationDecision.CANCELLED
    assert result.reason == "focus_lost"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {"shot_id": "shot-0002"},
            "shot_mismatch",
        ),
        (
            {"bird_id": 2},
            "bird_mismatch",
        ),
        (
            {"focused": False},
            "focus_lost",
        ),
        (
            {"phase": WorldPhase.PAUSED},
            "game_not_playing",
        ),
        (
            {"phase": WorldPhase.WON},
            "game_not_playing",
        ),
        (
            {"impact_detected": True},
            "flight_terminated",
        ),
        (
            {"settled": True},
            "flight_terminated",
        ),
        (
            {"ability_state": AbilityState.SPENT},
            "ability_unavailable",
        ),
    ],
)
def test_invalid_activation_conditions(
    changes,
    reason,
):
    gate = ActivationGate(INTENT, RELEASE)

    result = gate.poll(
        timestamp(0.5),
        observation(0.5, **changes),
    )

    assert result.decision == ActivationDecision.CANCELLED
    assert result.reason == reason


def test_unconfirmed_flight_waits():
    gate = ActivationGate(INTENT, RELEASE)

    result = gate.poll(
        timestamp(0.5),
        observation(
            0.5,
            flight_confirmed=False,
        ),
    )

    assert result.decision == ActivationDecision.WAIT
    assert result.reason == "flight_unconfirmed"


def test_stale_observation_waits():
    gate = ActivationGate(INTENT, RELEASE)

    result = gate.poll(
        timestamp(0.5),
        observation(0.3),
    )

    assert result.decision == ActivationDecision.WAIT
    assert result.reason == "stale_observation"


def test_unknown_ability_state_waits():
    gate = ActivationGate(INTENT, RELEASE)

    result = gate.poll(
        timestamp(0.5),
        observation(
            0.5,
            ability_state=AbilityState.UNKNOWN,
        ),
    )

    assert result.decision == ActivationDecision.WAIT


def test_future_observation_rejected():
    gate = ActivationGate(INTENT, RELEASE)

    result = gate.poll(
        timestamp(0.5),
        observation(0.6),
    )

    assert result.decision == ActivationDecision.CANCELLED
    assert result.reason == "future_observation"


def test_clock_regression_rejected():
    gate = ActivationGate(INTENT, RELEASE)

    gate.poll(
        timestamp(0.3),
        observation(0.3),
    )

    result = gate.poll(
        timestamp(0.2),
        observation(0.2),
    )

    assert result.decision == ActivationDecision.CANCELLED
    assert result.reason == "clock_regression"


def test_release_uncertainty_rejected():
    release = ReleaseEvent(
        started_ns=1_000_000_000,
        completed_ns=1_100_000_000,
    )

    gate = ActivationGate(INTENT, release)

    result = gate.poll(
        release.timestamp_ns + 500_000_000,
        observation(0.5),
    )

    assert result.decision == ActivationDecision.CANCELLED
    assert result.reason == "release_uncertainty"


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("timing_tolerance", 0.0),
        ("maximum_observation_age", -1.0),
        ("collision_margin", float("nan")),
    ],
)
def test_invalid_activation_config(
    parameter,
    value,
):
    with pytest.raises(ValueError):
        ActivationPolicyConfig(**{parameter: value})
