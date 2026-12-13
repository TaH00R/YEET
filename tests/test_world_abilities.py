import pytest

from yeet.world.abilities import (
    AbilityProfile,
    AbilityState,
    ActivationMode,
    BirdAbility,
    BirdSpecies,
    ability_profile,
    default_ability,
    initial_ability_state,
    resolve_ability,
)


@pytest.mark.parametrize(
    "species,expected",
    [
        (BirdSpecies.RED, BirdAbility.NONE),
        (BirdSpecies.CHUCK, BirdAbility.ACCELERATE),
        (BirdSpecies.BLUES, BirdAbility.SPLIT),
        (BirdSpecies.BOMB, BirdAbility.EXPLODE),
        (BirdSpecies.MATILDA, BirdAbility.EGG_DROP),
        (BirdSpecies.HAL, BirdAbility.BOOMERANG),
        (BirdSpecies.TERENCE, BirdAbility.NONE),
        (BirdSpecies.BUBBLES, BirdAbility.INFLATE),
        (BirdSpecies.STELLA, BirdAbility.BUBBLE_LIFT),
        (BirdSpecies.SILVER, BirdAbility.LOOP),
        (BirdSpecies.UNKNOWN, BirdAbility.UNKNOWN),
    ],
)
def test_default_ability(species, expected):
    assert default_ability(species).ability == expected


@pytest.mark.parametrize(
    "ability,activation",
    [
        (BirdAbility.NONE, ActivationMode.NONE),
        (BirdAbility.ACCELERATE, ActivationMode.TAP),
        (BirdAbility.SPLIT, ActivationMode.TAP),
        (BirdAbility.EXPLODE, ActivationMode.TAP),
        (BirdAbility.TARGETED_DASH, ActivationMode.TARGET),
        (BirdAbility.SHOCKWAVE, ActivationMode.TAP),
        (BirdAbility.UNKNOWN, ActivationMode.UNKNOWN),
    ],
)
def test_activation_mode(ability, activation):
    assert ability_profile(ability).activation == activation


def test_override_ability():
    profile = resolve_ability(
        BirdSpecies.RED,
        BirdAbility.TARGETED_DASH,
    )

    assert profile.ability == BirdAbility.TARGETED_DASH
    assert profile.activation == ActivationMode.TARGET


def test_override_does_not_modify_defaults():
    resolve_ability(
        BirdSpecies.RED,
        BirdAbility.TARGETED_DASH,
    )

    assert default_ability(BirdSpecies.RED).ability == BirdAbility.NONE


def test_disable_default_ability():
    profile = resolve_ability(
        BirdSpecies.BOMB,
        BirdAbility.NONE,
    )

    assert not profile.requires_activation


def test_resolve_default():
    assert resolve_ability(BirdSpecies.CHUCK) == default_ability(BirdSpecies.CHUCK)


@pytest.mark.parametrize(
    "ability,expected",
    [
        (BirdAbility.NONE, False),
        (BirdAbility.UNKNOWN, False),
        (BirdAbility.ACCELERATE, True),
        (BirdAbility.TARGETED_DASH, True),
    ],
)
def test_requires_activation(ability, expected):
    assert ability_profile(ability).requires_activation is expected


@pytest.mark.parametrize(
    "ability,expected",
    [
        (BirdAbility.NONE, AbilityState.UNAVAILABLE),
        (BirdAbility.UNKNOWN, AbilityState.UNKNOWN),
        (BirdAbility.EXPLODE, AbilityState.READY),
        (BirdAbility.ACCELERATE, AbilityState.READY),
    ],
)
def test_initial_state(ability, expected):
    assert initial_ability_state(ability_profile(ability)) == expected


@pytest.mark.parametrize(
    "ability,activation",
    [
        (BirdAbility.NONE, ActivationMode.TAP),
        (BirdAbility.EXPLODE, ActivationMode.NONE),
        (BirdAbility.UNKNOWN, ActivationMode.TAP),
        (BirdAbility.SPLIT, ActivationMode.UNKNOWN),
        ("invalid", ActivationMode.TAP),
        (BirdAbility.SPLIT, "invalid"),
    ],
)
def test_invalid_profile(ability, activation):
    expected = (
        TypeError
        if not isinstance(ability, BirdAbility)
        or not isinstance(activation, ActivationMode)
        else ValueError
    )
    with pytest.raises(expected):
        AbilityProfile(ability, activation)


def test_invalid_species():
    with pytest.raises(TypeError):
        default_ability("invalid")


def test_invalid_override():
    with pytest.raises(TypeError):
        resolve_ability(
            BirdSpecies.RED,
            "invalid",
        )
