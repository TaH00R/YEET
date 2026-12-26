import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeet.control.ability_effects import verify_dash_effect
from yeet.control.chuck_activation import launch_observed
from yeet.physics.ability_prediction import predict_ability
from yeet.physics.projectile import Projectile
from yeet.world.abilities import BirdAbility
from yeet.world.geometry import Point

FIXTURE = Path(__file__).parent / "fixtures" / "chuck_dashes.json"
DASHES = json.loads(FIXTURE.read_text())
CLEAN = [dash for dash in DASHES if dash["speed_after"] is not None]
INTERRUPTED = [dash for dash in DASHES if dash["speed_after"] is None]


@pytest.mark.parametrize("dash", CLEAN, ids=lambda dash: dash["source"])
def test_recorded_dash_speed_is_reproduced(dash):
    projectile = Projectile(Point(0, 0), Point(dash["speed_before"], 0), 0.001)

    branch = predict_ability(projectile, BirdAbility.ACCELERATE, 0.0).branches[0]

    assert branch.velocity_at(0.0).x == pytest.approx(dash["speed_after"], rel=0.04)


@pytest.mark.parametrize("dash", CLEAN, ids=lambda dash: dash["source"])
def test_recorded_dash_is_verified(dash):
    result = verify_dash_effect(dash["samples"], dash["activation_interval"])

    assert result["verified"]


@pytest.mark.parametrize("dash", INTERRUPTED, ids=lambda dash: dash["source"])
def test_dash_cut_short_by_impact_stays_unverified(dash):
    assert not verify_dash_effect(dash["samples"], dash["activation_interval"])[
        "verified"
    ]


@pytest.mark.parametrize("dash", CLEAN, ids=lambda dash: dash["source"])
def test_ordinary_flight_is_not_a_dash(dash):
    samples = [{**sample, "observed": sample["expected"]} for sample in dash["samples"]]

    assert not verify_dash_effect(samples, dash["activation_interval"])["verified"]
    assert not verify_dash_effect(dash["samples"], None)["verified"]


def test_long_flight_is_confirmed_by_its_tracked_activation():
    unchanged = SimpleNamespace(changed=False)

    assert launch_observed(SimpleNamespace(changed=True), None)
    assert launch_observed(unchanged, {"activation_input_sent": True})
    assert not launch_observed(unchanged, {"activation_input_sent": False})
    assert not launch_observed(None, None)
