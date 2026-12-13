import json
from dataclasses import asdict

from yeet.world.abilities import (
    AbilityProfile,
    AbilityState,
    ActivationMode,
    BirdAbility,
    BirdSpecies,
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
from yeet.world.state import (
    ObservationCoverage,
    PerceptionCoverage,
    WorldPhase,
    WorldState,
)

SCHEMA_VERSION = 1


def decode_point(data: dict) -> Point:
    return Point(
        x=data["x"],
        y=data["y"],
    )


def decode_bbox(data: dict) -> BoundingBox:
    return BoundingBox(
        x=data["x"],
        y=data["y"],
        width=data["width"],
        height=data["height"],
    )


def decode_observation(data: dict) -> EntityObservation:
    return EntityObservation(
        id=data["id"],
        center=decode_point(data["center"]),
        bbox=decode_bbox(data["bbox"]),
        score=data["score"],
    )


def decode_ability(data: dict) -> AbilityProfile:
    return AbilityProfile(
        ability=BirdAbility(data["ability"]),
        activation=ActivationMode(data["activation"]),
    )


def decode_bird(data: dict) -> Bird:
    return Bird(
        observation=decode_observation(data["observation"]),
        species=BirdSpecies(data["species"]),
        ability=decode_ability(data["ability"]),
        ability_state=AbilityState(data["ability_state"]),
        status=BirdStatus(data["status"]),
    )


def decode_pig(data: dict) -> Pig:
    return Pig(
        observation=decode_observation(data["observation"]),
        variant=PigVariant(data["variant"]),
    )


def decode_block(data: dict) -> Block:
    return Block(
        observation=decode_observation(data["observation"]),
        material=Material(data["material"]),
        shape=ObjectShape(data["shape"]),
        rotation=data["rotation"],
    )


def decode_slingshot(
    data: dict | None,
) -> Slingshot | None:
    if data is None:
        return None

    return Slingshot(
        bbox=decode_bbox(data["bbox"]),
        anchor=decode_point(data["anchor"]),
        scale=data["scale"],
        score=data["score"],
        method=data["method"],
        reused=data["reused"],
    )


def decode_coverage(data: dict) -> PerceptionCoverage:
    return PerceptionCoverage(
        birds=ObservationCoverage(data["birds"]),
        pigs=ObservationCoverage(data["pigs"]),
        blocks=ObservationCoverage(data["blocks"]),
    )


def state_to_dict(state: WorldState) -> dict:
    if not isinstance(state, WorldState):
        raise TypeError("Expected WorldState")

    return {
        "schema_version": SCHEMA_VERSION,
        "state": asdict(state),
    }


def state_from_dict(data: dict) -> WorldState:
    if not isinstance(data, dict):
        raise TypeError("Expected serialized state dictionary")

    version = data.get("schema_version")

    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError("Unsupported world state schema version")

    try:
        payload = data["state"]

        frame = payload["frame_size"]

        return WorldState(
            frame_id=payload["frame_id"],
            timestamp=payload["timestamp"],
            frame_size=FrameSize(
                width=frame["width"],
                height=frame["height"],
            ),
            phase=WorldPhase(payload["phase"]),
            birds=tuple(decode_bird(item) for item in payload["birds"]),
            pigs=tuple(decode_pig(item) for item in payload["pigs"]),
            blocks=tuple(decode_block(item) for item in payload["blocks"]),
            slingshot=decode_slingshot(payload["slingshot"]),
            score=payload["score"],
            high_score=payload["high_score"],
            coverage=decode_coverage(payload["coverage"]),
        )

    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid serialized world state") from exc


def serialize_state(
    state: WorldState,
    *,
    pretty: bool = False,
) -> str:
    return json.dumps(
        state_to_dict(state),
        indent=2 if pretty else None,
        separators=None if pretty else (",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def deserialize_state(payload: str) -> WorldState:
    if not isinstance(payload, str):
        raise TypeError("Expected JSON string")

    try:
        data = json.loads(payload)

    except json.JSONDecodeError as exc:
        raise ValueError("Invalid world state JSON") from exc

    return state_from_dict(data)
