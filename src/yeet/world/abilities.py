from dataclasses import dataclass
from enum import StrEnum


class BirdSpecies(StrEnum):
    RED = "red"
    CHUCK = "chuck"
    BLUES = "blues"
    BOMB = "bomb"
    MATILDA = "matilda"
    HAL = "hal"
    TERENCE = "terence"
    BUBBLES = "bubbles"
    STELLA = "stella"
    SILVER = "silver"
    UNKNOWN = "unknown"


class BirdAbility(StrEnum):
    NONE = "none"
    ACCELERATE = "accelerate"
    SPLIT = "split"
    EXPLODE = "explode"
    EGG_DROP = "egg_drop"
    BOOMERANG = "boomerang"
    INFLATE = "inflate"
    BUBBLE_LIFT = "bubble_lift"
    LOOP = "loop"
    TARGETED_DASH = "targeted_dash"
    SHOCKWAVE = "shockwave"
    UNKNOWN = "unknown"


class ActivationMode(StrEnum):
    NONE = "none"
    TAP = "tap"
    TARGET = "target"
    UNKNOWN = "unknown"


class AbilityState(StrEnum):
    UNAVAILABLE = "unavailable"
    READY = "ready"
    ACTIVATED = "activated"
    SPENT = "spent"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class AbilityProfile:
    ability: BirdAbility
    activation: ActivationMode

    def __post_init__(self) -> None:
        if not isinstance(self.ability, BirdAbility):
            raise TypeError("Invalid bird ability")

        if not isinstance(self.activation, ActivationMode):
            raise TypeError("Invalid activation mode")

        if self.ability == BirdAbility.NONE:
            if self.activation != ActivationMode.NONE:
                raise ValueError("Inactive ability cannot require activation")

        elif self.ability == BirdAbility.UNKNOWN:
            if self.activation != ActivationMode.UNKNOWN:
                raise ValueError("Unknown ability requires unknown activation")

        elif self.activation not in (
            ActivationMode.TAP,
            ActivationMode.TARGET,
        ):
            raise ValueError("Active ability requires an activation mode")

    @property
    def requires_activation(self) -> bool:
        return self.activation in (
            ActivationMode.TAP,
            ActivationMode.TARGET,
        )


def ability_profile(ability: BirdAbility) -> AbilityProfile:
    if ability == BirdAbility.NONE:
        activation = ActivationMode.NONE

    elif ability == BirdAbility.UNKNOWN:
        activation = ActivationMode.UNKNOWN

    elif ability == BirdAbility.TARGETED_DASH:
        activation = ActivationMode.TARGET

    else:
        activation = ActivationMode.TAP

    return AbilityProfile(
        ability=ability,
        activation=activation,
    )


DEFAULT_ABILITIES = {
    BirdSpecies.RED: BirdAbility.NONE,
    BirdSpecies.CHUCK: BirdAbility.ACCELERATE,
    BirdSpecies.BLUES: BirdAbility.SPLIT,
    BirdSpecies.BOMB: BirdAbility.EXPLODE,
    BirdSpecies.MATILDA: BirdAbility.EGG_DROP,
    BirdSpecies.HAL: BirdAbility.BOOMERANG,
    BirdSpecies.TERENCE: BirdAbility.NONE,
    BirdSpecies.BUBBLES: BirdAbility.INFLATE,
    BirdSpecies.STELLA: BirdAbility.BUBBLE_LIFT,
    BirdSpecies.SILVER: BirdAbility.LOOP,
    BirdSpecies.UNKNOWN: BirdAbility.UNKNOWN,
}


def default_ability(species: BirdSpecies) -> AbilityProfile:
    if not isinstance(species, BirdSpecies):
        raise TypeError("Invalid bird species")

    return ability_profile(DEFAULT_ABILITIES[species])


def resolve_ability(
    species: BirdSpecies,
    override: BirdAbility | None = None,
) -> AbilityProfile:
    if not isinstance(species, BirdSpecies):
        raise TypeError("Invalid bird species")

    if override is not None:
        return ability_profile(override)

    return default_ability(species)


def initial_ability_state(
    profile: AbilityProfile,
) -> AbilityState:
    if profile.ability == BirdAbility.NONE:
        return AbilityState.UNAVAILABLE

    if profile.ability == BirdAbility.UNKNOWN:
        return AbilityState.UNKNOWN

    return AbilityState.READY
