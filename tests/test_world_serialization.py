import json
from dataclasses import replace

import pytest

from yeet.world.abilities import (
    AbilityState,
    BirdAbility,
    BirdSpecies,
    default_ability,
    resolve_ability,
)
from yeet.world.entities import (
    Bird,
    BirdStatus,
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
    PigVariant,
    Slingshot,
)
from yeet.world.geometry import (
    BoundingBox,
    FrameSize,
    Point,
)
from yeet.world.serialization import (
    SCHEMA_VERSION,
    deserialize_state,
    serialize_state,
    state_from_dict,
    state_to_dict,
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
        bbox=BoundingBox(
            x - 10,
            y - 10,
            20,
            20,
        ),
        score=0.85,
    )


@pytest.fixture
def state():
    return WorldState(
        frame_id=1,
        timestamp=10.5,
        frame_size=FrameSize(1840, 1053),
        phase=WorldPhase.PLAYING,
        birds=(
            Bird(
                observation=observation(1, 511, 738),
                species=BirdSpecies.RED,
                ability=resolve_ability(
                    BirdSpecies.RED,
                    BirdAbility.TARGETED_DASH,
                ),
                ability_state=AbilityState.READY,
                status=BirdStatus.LOADED,
            ),
            Bird(
                observation=observation(2, 650, 825),
                species=BirdSpecies.CHUCK,
                ability=default_ability(BirdSpecies.CHUCK),
                status=BirdStatus.UNKNOWN,
            ),
        ),
        pigs=(
            Pig(
                observation(3, 1147, 680),
                PigVariant.HELMETED,
            ),
        ),
        blocks=(
            Block(
                observation=observation(4, 1100, 700),
                material=Material.WOOD,
                shape=ObjectShape.RECTANGLE,
                rotation=15.5,
            ),
        ),
        slingshot=Slingshot(
            bbox=BoundingBox(490, 752, 42, 90),
            anchor=Point(511, 738.5),
            scale=1.0,
            score=0.88,
            method="silhouette",
            reused=True,
        ),
        score=5000,
        high_score=33310,
        coverage=PerceptionCoverage(
            birds=ObservationCoverage.PARTIAL,
            pigs=ObservationCoverage.PARTIAL,
            blocks=ObservationCoverage.PARTIAL,
        ),
    )


def test_schema_version(state):
    assert state_to_dict(state)["schema_version"] == SCHEMA_VERSION


def test_dictionary_roundtrip(state):
    assert state_from_dict(state_to_dict(state)) == state


def test_json_roundtrip(state):
    assert deserialize_state(serialize_state(state)) == state


def test_pretty_json_roundtrip(state):
    payload = serialize_state(
        state,
        pretty=True,
    )

    assert "\n" in payload
    assert deserialize_state(payload) == state


def test_compact_json(state):
    payload = serialize_state(state)

    assert "\n" not in payload
    assert len(payload) < len(serialize_state(state, pretty=True))


def test_empty_state_roundtrip():
    state = WorldState(
        frame_id=0,
        timestamp=0.0,
        frame_size=FrameSize(100, 100),
    )

    assert deserialize_state(serialize_state(state)) == state


def test_tuple_restoration(state):
    restored = deserialize_state(serialize_state(state))

    assert isinstance(restored.birds, tuple)
    assert isinstance(restored.pigs, tuple)
    assert isinstance(restored.blocks, tuple)


def test_enum_restoration(state):
    restored = deserialize_state(serialize_state(state))

    assert restored.phase is WorldPhase.PLAYING

    assert restored.birds[0].species is BirdSpecies.RED

    assert restored.birds[0].ability.ability is BirdAbility.TARGETED_DASH


def test_geometry_restoration(state):
    restored = deserialize_state(serialize_state(state))

    assert isinstance(
        restored.birds[0].center,
        Point,
    )

    assert isinstance(
        restored.birds[0].bbox,
        BoundingBox,
    )


def test_unknown_scores(state):
    state = replace(
        state,
        score=None,
        high_score=None,
    )

    restored = deserialize_state(serialize_state(state))

    assert restored.score is None
    assert restored.high_score is None


def test_unknown_rotation(state):
    block = replace(
        state.blocks[0],
        rotation=None,
    )

    state = replace(
        state,
        blocks=(block,),
    )

    assert deserialize_state(serialize_state(state)) == state


def test_missing_slingshot(state):
    state = replace(
        state,
        slingshot=None,
    )

    assert deserialize_state(serialize_state(state)) == state


def test_deterministic_serialization(state):
    assert serialize_state(state) == serialize_state(state)


@pytest.mark.parametrize(
    "version",
    [0, 2, -1, None, True, "1"],
)
def test_unsupported_version(state, version):
    data = state_to_dict(state)
    data["schema_version"] = version

    with pytest.raises(ValueError):
        state_from_dict(data)


def test_missing_version(state):
    data = state_to_dict(state)

    del data["schema_version"]

    with pytest.raises(ValueError):
        state_from_dict(data)


def test_missing_state(state):
    data = state_to_dict(state)

    del data["state"]

    with pytest.raises(ValueError):
        state_from_dict(data)


@pytest.mark.parametrize(
    "payload",
    ["", "{", "invalid json", '{"state":'],
)
def test_invalid_json(payload):
    with pytest.raises(ValueError):
        deserialize_state(payload)


def test_invalid_root():
    with pytest.raises(TypeError):
        deserialize_state("[]")


def test_invalid_serialization_type():
    with pytest.raises(TypeError):
        serialize_state({})


def test_invalid_phase(state):
    data = state_to_dict(state)

    data["state"]["phase"] = "invalid"

    with pytest.raises(ValueError):
        state_from_dict(data)


def test_invalid_entity_score(state):
    data = json.loads(serialize_state(state))

    data["state"]["birds"][0]["observation"]["score"] = 1.5

    with pytest.raises(ValueError):
        state_from_dict(data)


def test_missing_entity_field(state):
    data = json.loads(serialize_state(state))

    del data["state"]["birds"][0]["species"]

    with pytest.raises(ValueError):
        state_from_dict(data)


def test_invalid_timestamp(state):
    data = state_to_dict(state)

    data["state"]["timestamp"] = float("nan")

    with pytest.raises(ValueError):
        state_from_dict(data)


def test_derived_properties_preserved(state):
    restored = deserialize_state(serialize_state(state))

    assert restored.bird_count == state.bird_count
    assert restored.pig_count == state.pig_count
    assert restored.ready_to_plan == state.ready_to_plan

    assert restored.birds_remaining == state.birds_remaining
