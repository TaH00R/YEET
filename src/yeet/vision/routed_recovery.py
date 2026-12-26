from dataclasses import replace
from math import hypot

from yeet.vision.detectors.species_router import BIRD_KINDS
from yeet.world.entities import BirdStatus
from yeet.world.geometry import BoundingBox


def supported_inventory_bird(bird, sling):
    extent = max(sling.bbox.width, sling.bbox.height)

    dx = (bird.center.x - sling.anchor.x) / extent
    dy = (bird.center.y - sling.anchor.y) / extent

    if bird.is_loaded:
        return hypot(dx, dy) <= 0.40

    return (
        bird.status
        not in (
            BirdStatus.IN_FLIGHT,
            BirdStatus.SPENT,
        )
        and abs(dx) <= 4.0
        and 0.15 <= dy <= 3.0
    )


def is_species_fragment(bird, birds):
    return any(
        other is not bird
        and other.species == bird.species
        and bird.bbox.area <= other.bbox.area * 0.35
        and bird.bbox.intersection_area(other.bbox) >= bird.bbox.area * 0.75
        for other in birds
    )


def discard_loaded_fragment(state, entities):
    loaded = state.loaded_bird

    if loaded is None:
        return state

    for entity in entities:
        if entity["kind"] not in BIRD_KINDS:
            continue

        box = BoundingBox(*(round(value) for value in entity["bbox"]))

        if (
            loaded.bbox.area <= box.area * 0.35
            and loaded.bbox.intersection_area(box) >= loaded.bbox.area * 0.50
        ):
            return replace(
                state,
                birds=tuple(bird for bird in state.birds if bird is not loaded),
            )

    return state


def preserves_entities(baseline, candidates):
    available = list(candidates)

    for entity in baseline:
        matches = [
            candidate
            for candidate in available
            if entity.bbox.iou(candidate.bbox) >= 0.30
        ]

        if not matches:
            return False

        best = max(
            matches,
            key=lambda candidate: entity.bbox.iou(candidate.bbox),
        )

        available.remove(best)

    return True


def exclude_pig_blocks(blocks, pigs):
    return tuple(
        block
        for block in blocks
        if not any(
            block.bbox.intersection_area(pig.bbox) >= block.bbox.area * 0.60
            for pig in pigs
        )
    )


def stabilize_entity(entity, candidates):
    observed = [
        entity,
        *(
            candidate
            for candidate in candidates
            if entity.bbox.iou(candidate.bbox) >= 0.30
        ),
    ]

    middle = sorted(observed, key=lambda item: item.bbox.area)[len(observed) // 2]

    if middle is entity:
        return entity

    return replace(
        entity,
        observation=replace(
            entity.observation,
            center=middle.center,
            bbox=middle.bbox,
        ),
    )


def stabilize_boxes(state, samples):
    pigs = tuple(
        stabilize_entity(pig, [item for sample in samples for item in sample.pigs])
        for pig in state.pigs
    )

    loaded = [
        sample.loaded_bird
        for sample in samples
        if sample.loaded_bird is not None
        and state.loaded_bird is not None
        and sample.loaded_bird.species == state.loaded_bird.species
    ]

    birds = tuple(
        stabilize_entity(bird, loaded) if bird.is_loaded else bird
        for bird in state.birds
    )

    return replace(
        state,
        birds=birds,
        pigs=pigs,
        blocks=exclude_pig_blocks(state.blocks, pigs),
    )


def resolve_loaded_species(state, samples, minimum_support=3):
    if type(minimum_support) is not int or minimum_support < 2:
        raise ValueError("Invalid loaded bird support")

    loaded = state.loaded_bird
    sling = state.slingshot

    if loaded is None or sling is None:
        return state

    observed = [
        sample.loaded_bird
        for sample in samples
        if sample.loaded_bird is not None
        and supported_inventory_bird(sample.loaded_bird, sling)
    ]

    if len(observed) < max(minimum_support, len(samples)):
        return state

    candidate = observed[-1]

    if candidate.species == loaded.species or any(
        bird.species != candidate.species or bird.bbox.iou(candidate.bbox) < 0.30
        for bird in observed
    ):
        return state

    resolved = replace(
        candidate,
        observation=replace(candidate.observation, id=loaded.id),
    )

    return replace(
        state,
        birds=tuple(resolved if bird is loaded else bird for bird in state.birds),
    )


def recover_transient_pigs(state, samples, minimum_support=2):
    if type(minimum_support) is not int or minimum_support < 1:
        raise ValueError("Invalid pig support")

    tracks = []

    for sample in samples:
        for pig in sample.pigs:
            if any(pig.bbox.iou(known.bbox) >= 0.30 for known in state.pigs):
                continue

            track = next(
                (items for items in tracks if items[-1].bbox.iou(pig.bbox) >= 0.30),
                None,
            )

            if track is None:
                tracks.append([pig])
            else:
                track.append(pig)

    next_id = max((entity.id for entity in state.entities), default=0) + 1
    recovered = []

    for track in tracks:
        if len(track) < minimum_support:
            continue

        pig = track[-1]
        recovered.append(replace(pig, observation=replace(pig.observation, id=next_id)))
        next_id += 1

    if not recovered:
        return state

    pigs = (*state.pigs, *recovered)

    return replace(
        state,
        pigs=pigs,
        blocks=exclude_pig_blocks(state.blocks, pigs),
    )


def select_recovery(baseline, routed):
    sling = baseline.slingshot
    loaded = routed.loaded_bird

    if (
        sling is None
        or loaded is None
        or not supported_inventory_bird(loaded, sling)
        or baseline.flying_birds
    ):
        return baseline

    if baseline.loaded_bird is not None:
        if (
            baseline.loaded_bird.species != loaded.species
            or baseline.loaded_bird.bbox.iou(loaded.bbox) < 0.30
        ):
            return baseline

        loaded = baseline.loaded_bird

    birds = [loaded]

    for source in (baseline.birds, routed.birds):
        for bird in source:
            if bird.is_loaded or not supported_inventory_bird(bird, sling):
                continue

            if any(bird.bbox.iou(existing.bbox) >= 0.30 for existing in birds):
                continue

            birds.append(replace(bird, status=BirdStatus.WAITING))

    birds = [
        bird for bird in birds if bird.is_loaded or not is_species_fragment(bird, birds)
    ]

    pigs = (
        routed.pigs if preserves_entities(baseline.pigs, routed.pigs) else baseline.pigs
    )

    used_ids = {entity.id for entity in (*pigs, *baseline.blocks)}

    next_id = (
        max(
            (entity.id for entity in (*baseline.entities, *routed.entities)),
            default=0,
        )
        + 1
    )

    merged = []

    for bird in birds:
        if bird.id in used_ids:
            bird = replace(
                bird,
                observation=replace(
                    bird.observation,
                    id=next_id,
                ),
            )

            next_id += 1

        used_ids.add(bird.id)
        merged.append(bird)

    state = replace(
        baseline,
        birds=tuple(merged),
        pigs=pigs,
        blocks=exclude_pig_blocks(baseline.blocks, pigs),
        coverage=replace(
            baseline.coverage,
            birds=routed.coverage.birds,
            pigs=(
                routed.coverage.pigs if pigs is routed.pigs else baseline.coverage.pigs
            ),
        ),
    )

    return state if state.ready_to_plan else baseline
