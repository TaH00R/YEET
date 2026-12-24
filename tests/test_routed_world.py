from dataclasses import replace

from yeet.vision.routed_world import apply_routed_observations
from yeet.world.abilities import BirdSpecies
from yeet.world.entities import Slingshot
from yeet.world.geometry import (
    BoundingBox,
    FrameSize,
    Point,
)
from yeet.world.state import (
    ObservationCoverage,
    WorldPhase,
    WorldState,
)


def state():
    return WorldState(
        frame_id=1,
        timestamp=1.0,
        frame_size=FrameSize(800, 600),
        phase=WorldPhase.PLAYING,
        slingshot=Slingshot(
            bbox=BoundingBox(90, 150, 30, 80),
            anchor=Point(105, 160),
            scale=1.0,
            score=0.99,
            method="test",
        ),
        score=5000,
    )


def entity(kind, x, y):
    return {
        "kind": kind,
        "bbox": [x, y, 20, 20],
        "score": 0.95,
    }


def test_routed_entities():
    result = apply_routed_observations(
        state(),
        [
            entity("blue", 95, 150),
            entity("pig", 400, 200),
        ],
        settled=True,
    )

    assert result.bird_count == 1
    assert result.pig_count == 1

    assert result.loaded_bird.species == BirdSpecies.BLUES
    assert result.score == 5000


def test_ambiguous_loaded_bird():
    result = apply_routed_observations(
        state(),
        [
            entity("blue", 95, 150),
            entity("red", 100, 150),
        ],
        settled=True,
    )

    assert result.loaded_bird is None


def test_unsettled_frame():
    result = apply_routed_observations(
        state(),
        [entity("red", 95, 150)],
    )

    assert result.loaded_bird is None


def test_partial_coverage():
    result = apply_routed_observations(
        state(),
        [entity("red", 95, 150)],
        settled=True,
    )

    assert result.coverage.birds == ObservationCoverage.PARTIAL
    assert result.birds_remaining is None


def test_invalid_boxes_discarded():
    result = apply_routed_observations(
        state(),
        [entity("pig", 1000, 1000)],
    )

    assert result.pig_count == 0


def test_nonplaying_state_preserved():
    original = replace(
        state(),
        phase=WorldPhase.PAUSED,
    )

    result = apply_routed_observations(
        original,
        [entity("red", 95, 150)],
    )

    assert result is original


def test_classical_corroboration_resolves_ambiguity():
    baseline = apply_routed_observations(
        state(),
        [entity("red", 95, 150)],
        settled=True,
    )

    result = apply_routed_observations(
        baseline,
        [
            entity("red", 95, 150),
            entity("blue", 100, 150),
        ],
        settled=True,
    )

    assert result.loaded_bird is not None
    assert result.loaded_bird.species == BirdSpecies.RED


def test_classical_species_conflict_rejected():
    baseline = apply_routed_observations(
        state(),
        [entity("red", 95, 150)],
        settled=True,
    )

    result = apply_routed_observations(
        baseline,
        [entity("blue", 95, 150)],
        settled=True,
    )

    assert result.loaded_bird is None
