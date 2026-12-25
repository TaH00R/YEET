from dataclasses import replace

from yeet.vision.adapters import resolve_species
from yeet.vision.detectors.metadata_catalog import reconcile_level
from yeet.vision.detectors.species_router import BIRD_KINDS
from yeet.world.abilities import (
    AbilityState,
    BirdAbility,
    ability_profile,
    initial_ability_state,
    resolve_ability,
)
from yeet.world.entities import (
    Bird,
    BirdStatus,
    EntityObservation,
    Pig,
)
from yeet.world.geometry import BoundingBox
from yeet.world.state import (
    ObservationCoverage,
    WorldPhase,
)


def create_observation(entity, identifier, frame_size):
    x, y, w, h = entity["bbox"]

    x0 = round(x)
    y0 = round(y)

    x1 = round(x + w)
    y1 = round(y + h)

    if x1 <= x0 or y1 <= y0:
        return None

    bbox = BoundingBox(
        x0,
        y0,
        x1 - x0,
        y1 - y0,
    ).clip(frame_size)

    if bbox is None:
        return None

    return EntityObservation(
        id=identifier,
        center=bbox.center,
        bbox=bbox,
        score=float(entity["score"]),
    )


def identify_loaded_bird(
    birds,
    slingshot,
    baseline_loaded=None,
):
    if slingshot is None:
        return None

    radius = slingshot.bbox.width * 0.8

    candidates = [
        bird for bird in birds if bird.center.distance_to(slingshot.anchor) <= radius
    ]

    if baseline_loaded is not None:
        corroborated = [
            bird
            for bird in candidates
            if bird.species == baseline_loaded.species
            and bird.bbox.iou(baseline_loaded.bbox) >= 0.30
        ]

        if len(corroborated) == 1:
            return corroborated[0].id

        return None

    if len(candidates) != 1:
        return None

    return candidates[0].id


def apply_routed_observations(
    state,
    entities,
    *,
    inventory=None,
    identity_verified=False,
    initial_frame=False,
    settled=False,
    standard_rules=False,
    ability_overrides=None,
):
    if state.phase != WorldPhase.PLAYING:
        return state

    if inventory is not None:
        audit = reconcile_level(
            entities,
            inventory,
            identity_verified=identity_verified,
            initial_frame=initial_frame,
        )

        entities = audit["entities"]

    overrides = ability_overrides or {}

    identifier = (
        max(
            (block.id for block in state.blocks),
            default=0,
        )
        + 1
    )

    birds = []
    pigs = []

    for entity in entities:
        kind = entity["kind"]

        if kind not in BIRD_KINDS and kind != "pig":
            continue

        observation = create_observation(
            entity,
            identifier,
            state.frame_size,
        )

        if observation is None:
            continue

        identifier += 1

        if kind == "pig":
            pigs.append(Pig(observation))
            continue

        species = resolve_species(kind)
        override = overrides.get(species)

        if standard_rules or override is not None:
            profile = resolve_ability(
                species,
                override,
            )
        else:
            profile = ability_profile(BirdAbility.UNKNOWN)

        ability_state = (
            AbilityState.UNAVAILABLE
            if profile.ability == BirdAbility.NONE
            else AbilityState.UNKNOWN
        )

        birds.append(
            Bird(
                observation=observation,
                species=species,
                ability=profile,
                ability_state=ability_state,
                status=BirdStatus.UNKNOWN,
            )
        )

    loaded_id = (
        identify_loaded_bird(
            birds,
            state.slingshot,
            state.loaded_bird,
        )
        if settled
        else None
    )

    birds = [
        replace(
            bird,
            ability_state=initial_ability_state(bird.ability),
        )
        if bird.id == loaded_id
        else bird
        for bird in birds
    ]

    birds = tuple(
        replace(
            bird,
            status=(BirdStatus.LOADED if bird.id == loaded_id else BirdStatus.UNKNOWN),
        )
        for bird in birds
    )

    coverage = replace(
        state.coverage,
        birds=ObservationCoverage.PARTIAL,
        pigs=ObservationCoverage.PARTIAL,
    )

    return replace(
        state,
        birds=birds,
        pigs=tuple(pigs),
        coverage=coverage,
    )
