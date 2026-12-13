from dataclasses import FrozenInstanceError, replace

import pytest

from yeet.world.abilities import (
    BirdSpecies,
    default_ability,
)
from yeet.world.entities import (
    Bird,
    BirdStatus,
    Block,
    EntityObservation,
    Pig,
    Slingshot,
)
from yeet.world.geometry import (
    BoundingBox,
    FrameSize,
    Point,
)
from yeet.world.state import (
    ObservationCoverage,
    PerceptionCoverage,
    WorldPhase,
    WorldState,
)


def observation(entity_id, x, y):
    return EntityObservation(
        id=entity_id,
        center=Point(x, y),
        bbox=BoundingBox(x - 10, y - 10, 20, 20),
        score=0.85,
    )


def make_bird(entity_id, x, y, status):
    return Bird(
        observation=observation(entity_id, x, y),
        species=BirdSpecies.RED,
        ability=default_ability(BirdSpecies.RED),
        status=status,
    )


@pytest.fixture
def state():
    return WorldState(
        frame_id=1,
        timestamp=10.0,
        frame_size=FrameSize(1840, 1053),
        phase=WorldPhase.PLAYING,
        birds=(
            make_bird(1, 509, 738, BirdStatus.LOADED),
            make_bird(2, 651, 826, BirdStatus.WAITING),
            make_bird(3, 689, 826, BirdStatus.WAITING),
        ),
        pigs=(Pig(observation(4, 1147, 680)),),
        slingshot=Slingshot(
            bbox=BoundingBox(490, 752, 42, 90),
            anchor=Point(511, 738.5),
            scale=1.0,
            score=0.88,
            method="silhouette",
        ),
        score=0,
        coverage=PerceptionCoverage(
            birds=ObservationCoverage.COMPLETE,
            pigs=ObservationCoverage.PARTIAL,
        ),
    )


def test_empty_state():
    state = WorldState(
        frame_id=0,
        timestamp=0.0,
        frame_size=FrameSize(100, 100),
    )

    assert state.entities == ()
    assert state.entity_count == 0
    assert state.loaded_bird is None
    assert state.slingshot is None
    assert state.score is None
    assert state.birds_remaining is None
    assert not state.ready_to_plan
    assert not state.terminal


def test_entity_counts(state):
    assert state.bird_count == 3
    assert state.pig_count == 1
    assert state.block_count == 0
    assert state.entity_count == 4


def test_loaded_bird(state):
    assert state.loaded_bird.id == 1


def test_waiting_birds(state):
    assert tuple(bird.id for bird in state.waiting_birds) == (2, 3)


def test_flying_birds(state):
    bird = replace(
        state.birds[1],
        status=BirdStatus.IN_FLIGHT,
    )

    updated = replace(
        state,
        birds=(state.birds[0], bird),
    )

    assert updated.flying_birds == (bird,)
    assert not updated.ready_to_plan


def test_remaining_birds(state):
    assert state.birds_remaining == 3


def test_unknown_remaining_birds(state):
    coverage = replace(
        state.coverage,
        birds=ObservationCoverage.PARTIAL,
    )

    updated = replace(
        state,
        coverage=coverage,
    )

    assert updated.bird_count == 3
    assert updated.birds_remaining is None


def test_unknown_bird_status(state):
    bird = replace(
        state.birds[1],
        status=BirdStatus.UNKNOWN,
    )

    updated = replace(
        state,
        birds=(state.birds[0], bird),
    )

    assert updated.birds_remaining is None


def test_spent_bird_not_remaining(state):
    bird = replace(
        state.birds[1],
        status=BirdStatus.SPENT,
    )

    updated = replace(
        state,
        birds=(state.birds[0], bird),
    )

    assert updated.birds_remaining == 1


def test_ready_to_plan(state):
    assert state.ready_to_plan


@pytest.mark.parametrize(
    "phase",
    [
        WorldPhase.UNKNOWN,
        WorldPhase.LOADING,
        WorldPhase.MENU,
        WorldPhase.PAUSED,
        WorldPhase.WON,
        WorldPhase.LOST,
    ],
)
def test_not_playing(state, phase):
    assert not replace(
        state,
        phase=phase,
    ).ready_to_plan


def test_no_slingshot(state):
    updated = replace(
        state,
        slingshot=None,
    )

    assert updated.coordinates is None
    assert updated.relative_position(Point(100, 100)) is None
    assert not updated.ready_to_plan


def test_no_loaded_bird(state):
    updated = replace(
        state,
        birds=state.waiting_birds,
    )

    assert updated.loaded_bird is None
    assert not updated.ready_to_plan


def test_no_detected_pigs(state):
    updated = replace(
        state,
        pigs=(),
    )

    assert updated.pig_count == 0
    assert not updated.ready_to_plan
    assert not updated.terminal


@pytest.mark.parametrize(
    "phase,expected",
    [
        (WorldPhase.WON, True),
        (WorldPhase.LOST, True),
        (WorldPhase.PLAYING, False),
        (WorldPhase.UNKNOWN, False),
    ],
)
def test_terminal_state(state, phase, expected):
    assert (
        replace(
            state,
            phase=phase,
        ).terminal
        is expected
    )


def test_entity_lookup(state):
    assert state.entity_by_id(1) == state.loaded_bird
    assert state.entity_by_id(4) == state.pigs[0]
    assert state.entity_by_id(999) is None


def test_normalized_position(state):
    assert state.normalized_position(Point(920, 526.5)) == Point(0.5, 0.5)


def test_relative_position(state):
    result = state.relative_position(Point(1147.24, 679.69))

    assert result.as_tuple() == pytest.approx((636.24, 58.81))


def test_duplicate_entity_id(state):
    pig = Pig(observation(1, 1000, 700))

    with pytest.raises(ValueError):
        replace(state, pigs=(pig,))


def test_multiple_loaded_birds(state):
    second = replace(
        state.birds[1],
        status=BirdStatus.LOADED,
    )

    with pytest.raises(ValueError):
        replace(
            state,
            birds=(state.birds[0], second),
        )


def test_entity_outside_frame(state):
    pig = Pig(observation(5, 2000, 700))

    with pytest.raises(ValueError):
        replace(state, pigs=(pig,))


def test_slingshot_outside_frame(state):
    slingshot = replace(
        state.slingshot,
        anchor=Point(-10, 100),
    )

    with pytest.raises(ValueError):
        replace(state, slingshot=slingshot)


def test_unobserved_collection(state):
    coverage = replace(
        state.coverage,
        birds=ObservationCoverage.UNOBSERVED,
    )

    with pytest.raises(ValueError):
        replace(state, coverage=coverage)


def test_invalid_coverage():
    with pytest.raises(TypeError):
        PerceptionCoverage(birds="invalid")


def test_block_collection(state):
    block = Block(observation(5, 1100, 700))

    coverage = replace(
        state.coverage,
        blocks=ObservationCoverage.PARTIAL,
    )

    updated = replace(
        state,
        blocks=(block,),
        coverage=coverage,
    )

    assert updated.block_count == 1
    assert updated.entity_count == 5
    assert updated.entity_by_id(5) == block


def test_mutable_collection_rejected(state):
    with pytest.raises(TypeError):
        replace(
            state,
            birds=list(state.birds),
        )


def test_invalid_entity_type(state):
    with pytest.raises(TypeError):
        replace(
            state,
            birds=state.pigs,
        )


@pytest.mark.parametrize(
    "frame_id",
    [-1, True, 1.5],
)
def test_invalid_frame_id(state, frame_id):
    with pytest.raises(ValueError):
        replace(state, frame_id=frame_id)


@pytest.mark.parametrize(
    "timestamp",
    [-1, float("nan"), float("inf")],
)
def test_invalid_timestamp(state, timestamp):
    with pytest.raises(ValueError):
        replace(state, timestamp=timestamp)


@pytest.mark.parametrize(
    "score",
    [-1, True, 1.5],
)
def test_invalid_score(state, score):
    with pytest.raises(ValueError):
        replace(state, score=score)


def test_unknown_score(state):
    updated = replace(
        state,
        score=None,
    )

    assert updated.score is None
    assert state.score == 0


def test_state_immutable(state):
    with pytest.raises(FrozenInstanceError):
        state.score = 5000


def test_snapshot_independence(state):
    updated = replace(
        state,
        frame_id=2,
        timestamp=11.0,
        score=5000,
    )

    assert state.frame_id == 1
    assert state.score == 0
    assert updated.frame_id == 2
    assert updated.score == 5000
