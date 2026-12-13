from unittest.mock import Mock

import pytest

from yeet.vision.adapters import (
    adapt_bird,
    adapt_observation,
    adapt_pig,
    adapt_slingshot,
    resolve_species,
)
from yeet.vision.detectors.slingshot import SlingshotDetection
from yeet.world.abilities import (
    AbilityState,
    BirdAbility,
    BirdSpecies,
)
from yeet.world.entities import BirdStatus, PigVariant
from yeet.world.geometry import BoundingBox, Point


@pytest.fixture
def detection():
    return Mock(
        kind="red",
        center=(110.0, 110.0),
        bbox=(100, 100, 20, 20),
        score=0.85,
    )


@pytest.mark.parametrize(
    "kind,species",
    [
        ("red", BirdSpecies.RED),
        ("yellow", BirdSpecies.CHUCK),
        ("blue", BirdSpecies.BLUES),
        ("black", BirdSpecies.BOMB),
        ("white", BirdSpecies.MATILDA),
        ("green", BirdSpecies.HAL),
        ("terence", BirdSpecies.TERENCE),
        ("orange", BirdSpecies.BUBBLES),
        ("pink", BirdSpecies.STELLA),
        ("silver", BirdSpecies.SILVER),
        ("invalid", BirdSpecies.UNKNOWN),
        (" Red ", BirdSpecies.RED),
    ],
)
def test_species_mapping(kind, species):
    assert resolve_species(kind) == species


def test_adapt_observation(detection):
    result = adapt_observation(detection, 1)

    assert result.id == 1
    assert result.center == Point(110, 110)
    assert result.bbox == BoundingBox(100, 100, 20, 20)
    assert result.score == 0.85


def test_adapt_bird(detection):
    result = adapt_bird(detection, 1)

    assert result.species == BirdSpecies.RED
    assert result.status == BirdStatus.UNKNOWN
    assert result.ability.ability == BirdAbility.UNKNOWN
    assert result.ability_state == AbilityState.UNKNOWN


def test_standard_red(detection):
    result = adapt_bird(
        detection,
        1,
        standard_rules=True,
    )

    assert result.ability.ability == BirdAbility.NONE
    assert result.ability_state == AbilityState.UNAVAILABLE


def test_standard_chuck(detection):
    detection.kind = "yellow"

    result = adapt_bird(
        detection,
        1,
        standard_rules=True,
    )

    assert result.species == BirdSpecies.CHUCK
    assert result.ability.ability == BirdAbility.ACCELERATE
    assert result.ability_state == AbilityState.UNKNOWN


def test_special_ability(detection):
    result = adapt_bird(
        detection,
        1,
        ability_override=BirdAbility.TARGETED_DASH,
    )

    assert result.ability.ability == BirdAbility.TARGETED_DASH


def test_loaded_bird(detection):
    result = adapt_bird(
        detection,
        1,
        status=BirdStatus.LOADED,
    )

    assert result.is_loaded


def test_adapt_pig(detection):
    result = adapt_pig(detection, 2)

    assert result.id == 2
    assert result.variant == PigVariant.UNKNOWN
    assert result.center == Point(110, 110)


@pytest.mark.parametrize("reused", [False, True])
def test_adapt_slingshot(reused):
    detection = SlingshotDetection(
        bbox=(490, 752, 42, 90),
        anchor=(511.0, 738.5),
        score=0.88,
        scale=1.0,
        method="silhouette",
    )

    result = adapt_slingshot(
        detection,
        reused=reused,
    )

    assert result.anchor == Point(511, 738.5)
    assert result.method == "silhouette"
    assert result.reused is reused
