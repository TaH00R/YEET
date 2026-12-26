import pytest

from yeet.control.ability_activation import (
    ActivationDecision,
    ActivationGate,
    ActivationIntent,
    ActivationObservation,
    ActivationPolicyConfig,
)
from yeet.control.timed_mouse import ReleaseEvent
from yeet.physics.area_damage import AreaDamageConfig
from yeet.world.abilities import AbilityState, BirdAbility
from yeet.world.state import WorldPhase


def setup_gate(early):
    release = ReleaseEvent(
        started_ns=0,
        completed_ns=20_000_000,
    )

    intent = ActivationIntent(
        shot_id="test",
        bird_id=1,
        ability=BirdAbility.SPLIT,
        activation_time=0.7,
        latest_activation_time=1.0,
    )

    gate = ActivationGate(
        intent,
        release,
        config=ActivationPolicyConfig(
            maximum_observation_age=0.12,
            allow_early_activation=early,
        ),
    )

    return gate, release


def observe(now, age=0.01):
    return ActivationObservation(
        shot_id="test",
        bird_id=1,
        captured_ns=now - round(age * 1e9),
        phase=WorldPhase.PLAYING,
        ability_state=AbilityState.READY,
        focused=True,
        flight_confirmed=True,
    )


def test_early_activation():
    gate, release = setup_gate(True)

    now = release.timestamp_ns + 680_000_000

    result = gate.poll(now, observe(now))

    assert result.decision == ActivationDecision.WOULD_ACTIVATE


def test_default_timing_preserved():
    gate, release = setup_gate(False)

    now = release.timestamp_ns + 680_000_000

    assert gate.poll(now, observe(now)).decision == ActivationDecision.WAIT


def test_activation_too_early():
    gate, release = setup_gate(True)

    now = release.timestamp_ns + 660_000_000

    assert gate.poll(now, observe(now)).decision == ActivationDecision.WAIT


def test_activation_too_late():
    gate, release = setup_gate(True)

    now = release.timestamp_ns + 740_000_000

    assert gate.poll(now, observe(now)).decision == ActivationDecision.CANCELLED


def test_stale_observation_still_blocked():
    gate, release = setup_gate(True)

    now = release.timestamp_ns + 680_000_000

    result = gate.poll(
        now,
        observe(now, age=0.2),
    )

    assert result.decision == ActivationDecision.WAIT
    assert result.reason == "stale_observation"


def test_activation_only_once():
    gate, release = setup_gate(True)

    now = release.timestamp_ns + 680_000_000

    assert gate.poll(now, observe(now)).decision == ActivationDecision.WOULD_ACTIVATE

    assert gate.poll(now, observe(now)).decision == ActivationDecision.CONSUMED


@pytest.mark.parametrize(
    ("ability", "expected"),
    [
        (BirdAbility.EXPLODE, 40000),
        (BirdAbility.SHOCKWAVE, 20000),
        (BirdAbility.EGG_DROP, 20000),
        (BirdAbility.SPLIT, 0),
    ],
)
def test_area_damage_budget(ability, expected):
    config = AreaDamageConfig(
        explosion_budget=40000,
        shockwave_budget=20000,
        egg_drop_budget=20000,
    )

    assert config.budget_for(ability) == expected


def test_default_egg_budget_disabled():
    assert AreaDamageConfig().budget_for(BirdAbility.EGG_DROP) == 0


def test_negative_egg_budget():
    with pytest.raises(ValueError):
        AreaDamageConfig(egg_drop_budget=-1)
