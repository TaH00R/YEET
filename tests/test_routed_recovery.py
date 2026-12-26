from dataclasses import replace

import pytest

from yeet.vision.routed_recovery import (
    discard_loaded_fragment,
    is_species_fragment,
    recover_transient_pigs,
    resolve_loaded_species,
    select_recovery,
    stabilize_boxes,
)
from yeet.world.abilities import BirdSpecies, default_ability
from yeet.world.entities import (
    Bird,
    BirdStatus,
    EntityObservation,
    Pig,
    Slingshot,
)
from yeet.world.geometry import BoundingBox, FrameSize, Point
from yeet.world.state import (
    ObservationCoverage,
    PerceptionCoverage,
    WorldPhase,
    WorldState,
)


def observation(identifier, x, y):
    return EntityObservation(
        identifier,
        Point(x, y),
        BoundingBox(x - 10, y - 10, 20, 20),
        0.9,
    )


def bird(identifier, x, y, species, status=BirdStatus.WAITING):
    return Bird(
        observation(identifier, x, y),
        species,
        default_ability(species),
        status=status,
    )


def baseline():
    return WorldState(
        frame_id=1,
        timestamp=0.0,
        frame_size=FrameSize(1840, 1053),
        phase=WorldPhase.PLAYING,
        birds=(bird(1, 450, 740, BirdSpecies.RED),),
        pigs=(Pig(observation(2, 1100, 800)),),
        slingshot=Slingshot(
            BoundingBox(480, 660, 35, 90),
            Point(500, 670),
            0.8,
            0.9,
            "test",
        ),
        coverage=PerceptionCoverage(
            birds=ObservationCoverage.PARTIAL,
            pigs=ObservationCoverage.PARTIAL,
        ),
    )


def test_remote_birds_removed():
    state = baseline()

    routed = replace(
        state,
        birds=(
            bird(
                3,
                500,
                670,
                BirdSpecies.BLUES,
                BirdStatus.LOADED,
            ),
            bird(4, 450, 740, BirdSpecies.RED),
            bird(5, 420, 740, BirdSpecies.BOMB),
            bird(6, 1000, 790, BirdSpecies.BLUES),
            bird(7, 1300, 790, BirdSpecies.BLUES),
        ),
    )

    result = select_recovery(state, routed)

    assert result.ready_to_plan
    assert result.bird_count == 3


def test_classical_queue_entity_preserved():
    state = baseline()

    routed = replace(
        state,
        birds=(
            bird(
                3,
                500,
                670,
                BirdSpecies.BLUES,
                BirdStatus.LOADED,
            ),
            bird(4, 450, 740, BirdSpecies.BLUES),
        ),
        pigs=(Pig(observation(5, 1300, 800)),),
    )

    result = select_recovery(state, routed)

    assert result.ready_to_plan
    assert result.bird_count == 2
    assert result.waiting_birds[0].species == BirdSpecies.RED
    assert result.pigs == state.pigs


def test_loaded_species_conflict_rejected():
    state = baseline()

    state = replace(
        state,
        birds=(
            bird(
                3,
                500,
                670,
                BirdSpecies.RED,
                BirdStatus.LOADED,
            ),
            *state.birds,
        ),
    )

    routed = replace(
        state,
        birds=(
            bird(
                4,
                500,
                670,
                BirdSpecies.BLUES,
                BirdStatus.LOADED,
            ),
        ),
    )

    assert select_recovery(state, routed) is state


def sized_bird(identifier, x, y, size, species):
    result = bird(identifier, x, y, species)

    return replace(
        result,
        observation=EntityObservation(
            identifier,
            Point(x, y),
            BoundingBox(x - size // 2, y - size // 2, size, size),
            0.9,
        ),
    )


def fragment_count(species):
    state = replace(baseline(), birds=())
    routed = replace(
        state,
        birds=(
            bird(3, 500, 670, BirdSpecies.BLUES, BirdStatus.LOADED),
            sized_bird(4, 422, 742, 14, species),
            sized_bird(5, 420, 740, 40, BirdSpecies.MATILDA),
        ),
    )

    return select_recovery(state, routed).bird_count


def test_same_species_fragment_removed():
    assert fragment_count(BirdSpecies.MATILDA) == 2


def test_distinct_species_overlap_preserved():
    assert fragment_count(BirdSpecies.RED) == 3


def with_pigs(*positions):
    return replace(
        baseline(),
        pigs=tuple(
            Pig(observation(10 + index, x, 800)) for index, x in enumerate(positions)
        ),
    )


def test_blinking_pig_is_recovered_with_unique_identity():
    state = with_pigs(1100, 1300)
    result = recover_transient_pigs(state, [with_pigs(900, 1100, 1300)] * 2)

    assert [pig.center.x for pig in result.pigs] == [1100, 1300, 900]
    assert len({entity.id for entity in result.entities}) == len(result.entities)
    assert result.coverage == state.coverage


def test_single_frame_pig_is_not_recovered():
    state = with_pigs(1100)

    assert (
        recover_transient_pigs(
            state,
            [with_pigs(900, 1100), with_pigs(1100), with_pigs(1300, 1100)],
        )
        is state
    )


def test_missing_pig_in_samples_preserves_known_pigs():
    state = with_pigs(900, 1100)

    assert recover_transient_pigs(state, [with_pigs(1100)] * 3) is state


def resized(entity, width, height):
    bbox = BoundingBox(
        round(entity.center.x - width / 2),
        round(entity.center.y - height / 2),
        width,
        height,
    )

    return replace(entity, observation=replace(entity.observation, bbox=bbox))


def loaded_scene(size, pig_size):
    state = with_pigs(1100)
    loaded = bird(1, 500, 670, BirdSpecies.BLUES, BirdStatus.LOADED)

    return replace(
        state,
        birds=(resized(loaded, *size),),
        pigs=(resized(state.pigs[0], *pig_size),),
    )


def test_blink_does_not_change_planning_boxes():
    blinking = loaded_scene((17, 17), (37, 35))
    result = stabilize_boxes(blinking, [loaded_scene((12, 16), (46, 42))] * 3)

    assert result.loaded_bird.bbox.width == 12
    assert result.pigs[0].bbox.width == 46
    assert result.pigs[0].id == blinking.pigs[0].id


def test_single_blinking_sample_is_ignored():
    steady = loaded_scene((12, 16), (46, 42))
    samples = [steady, loaded_scene((17, 17), (37, 35)), steady]

    result = stabilize_boxes(steady, samples)

    assert result.loaded_bird.bbox == steady.loaded_bird.bbox
    assert result.pigs[0].bbox == steady.pigs[0].bbox


def test_box_stabilization_requires_same_species():
    blues = loaded_scene((17, 17), (46, 42))
    other = replace(
        blues,
        birds=(resized(bird(1, 500, 670, BirdSpecies.RED, BirdStatus.LOADED), 12, 16),),
    )

    assert stabilize_boxes(blues, [other] * 3).loaded_bird == blues.loaded_bird


def boxed(identifier, x, y, width, height):
    entity = bird(identifier, 400, 700, BirdSpecies.MATILDA)
    bbox = BoundingBox(x, y, width, height)

    return replace(
        entity,
        observation=replace(entity.observation, bbox=bbox, center=bbox.center),
    )


def test_fragment_crossing_the_parent_edge_is_removed():
    parent = boxed(1, 390, 709, 38, 44)
    fragment = boxed(2, 402, 737, 15, 18)

    assert is_species_fragment(fragment, [parent, fragment])
    assert not is_species_fragment(parent, [parent, fragment])


def test_similar_overlapping_birds_are_not_fragments():
    first = boxed(1, 390, 709, 38, 44)
    second = boxed(2, 398, 712, 36, 42)

    assert not is_species_fragment(second, [first, second])


def with_species(state, species, box):
    x, y, width, height = box
    bbox = BoundingBox(x, y, width, height)

    birds = tuple(
        replace(
            item,
            species=species,
            ability=default_ability(species),
            observation=replace(item.observation, bbox=bbox, center=bbox.center),
        )
        if item.is_loaded
        else item
        for item in state.birds
    )

    return replace(state, birds=birds)


def loaded_box(state, size):
    anchor = state.slingshot.anchor

    return (round(anchor.x - size / 2), round(anchor.y - size / 2), size, size)


def test_misread_planning_frame_follows_unanimous_samples():
    state = loaded_scene((12, 16), (46, 42))
    wrong = with_species(state, BirdSpecies.BUBBLES, loaded_box(state, 9))
    right = with_species(state, BirdSpecies.CHUCK, loaded_box(state, 12))

    result = resolve_loaded_species(wrong, [right] * 3)

    assert result.loaded_bird.species is BirdSpecies.CHUCK
    assert result.loaded_bird.id == wrong.loaded_bird.id
    assert len(result.birds) == len(wrong.birds)


def test_disputed_samples_keep_the_planning_species():
    state = loaded_scene((12, 16), (46, 42))
    wrong = with_species(state, BirdSpecies.BUBBLES, loaded_box(state, 9))
    right = with_species(state, BirdSpecies.CHUCK, loaded_box(state, 12))

    assert resolve_loaded_species(wrong, [right, wrong, right]) is wrong
    assert resolve_loaded_species(wrong, [right, right]) is wrong


@pytest.mark.parametrize(
    ("species", "fragment", "learned_box"),
    [
        (BirdSpecies.BUBBLES, (446, 752, 9, 10), [429, 741, 28, 26]),
        (BirdSpecies.BUBBLES, (446, 752, 9, 10), [429, 741, 23, 22]),
        (BirdSpecies.CHUCK, (435, 743, 12, 11), [427, 741, 28, 26]),
    ],
)
def test_recorded_loaded_fragment_is_discarded(species, fragment, learned_box):
    state = with_species(loaded_scene((12, 16), (46, 42)), species, fragment)
    learned = [{"kind": "yellow", "score": 0.43, "bbox": learned_box}]

    result = discard_loaded_fragment(state, learned)

    assert result.loaded_bird is None
    assert len(result.birds) == len(state.birds) - 1


@pytest.mark.parametrize(
    "learned",
    [
        {"kind": "orange", "score": 0.5, "bbox": [445, 751, 12, 12]},
        {"kind": "yellow", "score": 0.5, "bbox": [380, 818, 28, 26]},
        {"kind": "pig", "score": 0.5, "bbox": [429, 741, 28, 26]},
    ],
)
def test_complete_loaded_bird_is_kept(learned):
    state = with_species(
        loaded_scene((12, 16), (46, 42)), BirdSpecies.BUBBLES, (446, 752, 9, 10)
    )

    assert discard_loaded_fragment(state, [learned]) is state
