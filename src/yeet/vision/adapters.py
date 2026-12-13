from yeet.vision.detectors.base import Detection
from yeet.vision.detectors.slingshot import SlingshotDetection
from yeet.world.abilities import (
    AbilityState,
    BirdAbility,
    BirdSpecies,
    ability_profile,
    resolve_ability,
)
from yeet.world.entities import (
    Bird,
    BirdStatus,
    EntityObservation,
    Pig,
    Slingshot,
)
from yeet.world.geometry import BoundingBox, Point

SPECIES_MAP = {
    "red": BirdSpecies.RED,
    "yellow": BirdSpecies.CHUCK,
    "chuck": BirdSpecies.CHUCK,
    "blue": BirdSpecies.BLUES,
    "blues": BirdSpecies.BLUES,
    "black": BirdSpecies.BOMB,
    "bomb": BirdSpecies.BOMB,
    "white": BirdSpecies.MATILDA,
    "matilda": BirdSpecies.MATILDA,
    "green": BirdSpecies.HAL,
    "hal": BirdSpecies.HAL,
    "terence": BirdSpecies.TERENCE,
    "orange": BirdSpecies.BUBBLES,
    "bubbles": BirdSpecies.BUBBLES,
    "pink": BirdSpecies.STELLA,
    "stella": BirdSpecies.STELLA,
    "silver": BirdSpecies.SILVER,
}


def resolve_species(kind: str) -> BirdSpecies:
    return SPECIES_MAP.get(
        kind.strip().lower(),
        BirdSpecies.UNKNOWN,
    )


def adapt_observation(
    detection: Detection,
    entity_id: int,
) -> EntityObservation:
    return EntityObservation(
        id=entity_id,
        center=Point(
            float(detection.center[0]),
            float(detection.center[1]),
        ),
        bbox=BoundingBox(*map(int, detection.bbox)),
        score=float(detection.score),
    )


def adapt_bird(
    detection: Detection,
    entity_id: int,
    *,
    status: BirdStatus = BirdStatus.UNKNOWN,
    ability_override: BirdAbility | None = None,
    standard_rules: bool = False,
) -> Bird:
    species = resolve_species(detection.kind)

    if ability_override is not None or standard_rules:
        profile = resolve_ability(
            species,
            ability_override,
        )
    else:
        profile = ability_profile(BirdAbility.UNKNOWN)

    state = (
        AbilityState.UNAVAILABLE
        if profile.ability == BirdAbility.NONE
        else AbilityState.UNKNOWN
    )

    return Bird(
        observation=adapt_observation(
            detection,
            entity_id,
        ),
        species=species,
        ability=profile,
        ability_state=state,
        status=status,
    )


def adapt_pig(
    detection: Detection,
    entity_id: int,
) -> Pig:
    return Pig(
        observation=adapt_observation(
            detection,
            entity_id,
        ),
    )


def adapt_slingshot(
    detection: SlingshotDetection,
    *,
    reused: bool = False,
) -> Slingshot:
    return Slingshot(
        bbox=BoundingBox(*map(int, detection.bbox)),
        anchor=Point(
            float(detection.anchor[0]),
            float(detection.anchor[1]),
        ),
        scale=float(detection.scale),
        score=float(detection.score),
        method=detection.method,
        reused=reused,
    )
