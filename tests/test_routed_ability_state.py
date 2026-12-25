from yeet.vision.routed_world import apply_routed_observations
from yeet.world.abilities import (
    AbilityState,
    BirdAbility,
    BirdSpecies,
)
from yeet.world.entities import Slingshot
from yeet.world.geometry import (
    BoundingBox,
    FrameSize,
    Point,
)
from yeet.world.state import WorldPhase, WorldState


def make_world():
    return WorldState(
        frame_id=1,
        timestamp=1.0,
        frame_size=FrameSize(400, 300),
        phase=WorldPhase.PLAYING,
        slingshot=Slingshot(
            bbox=BoundingBox(90, 100, 20, 50),
            anchor=Point(100, 100),
            scale=1.0,
            score=1.0,
            method="test",
        ),
    )


def entity(kind, x=95, y=95):
    return {
        "kind": kind,
        "bbox": [x, y, 10, 10],
        "score": 0.99,
    }


def test_loaded_chuck_ability_ready():
    state = apply_routed_observations(
        make_world(),
        [entity("yellow")],
        settled=True,
        standard_rules=True,
    )

    assert state.loaded_bird is not None
    assert state.loaded_bird.species == BirdSpecies.CHUCK
    assert state.loaded_bird.ability.ability == BirdAbility.ACCELERATE
    assert state.loaded_bird.ability_state == AbilityState.READY


def test_loaded_red_ability_unavailable():
    state = apply_routed_observations(
        make_world(),
        [entity("red")],
        settled=True,
        standard_rules=True,
    )

    assert state.loaded_bird is not None
    assert state.loaded_bird.ability_state == AbilityState.UNAVAILABLE


def test_unverified_ability_remains_unknown():
    state = apply_routed_observations(
        make_world(),
        [entity("yellow")],
        settled=True,
        standard_rules=False,
    )

    assert state.loaded_bird is not None
    assert state.loaded_bird.ability.ability == BirdAbility.UNKNOWN
    assert state.loaded_bird.ability_state == AbilityState.UNKNOWN


def test_unsettled_bird_not_ready():
    state = apply_routed_observations(
        make_world(),
        [entity("yellow")],
        settled=False,
        standard_rules=True,
    )

    assert state.loaded_bird is None

    assert all(bird.ability_state != AbilityState.READY for bird in state.birds)


def test_only_loaded_bird_ready():
    state = apply_routed_observations(
        make_world(),
        [
            entity("yellow"),
            entity("yellow", x=40, y=140),
        ],
        settled=True,
        standard_rules=True,
    )

    assert state.loaded_bird is not None

    ready = [bird for bird in state.birds if bird.ability_state == AbilityState.READY]

    assert len(ready) == 1
    assert ready[0].id == state.loaded_bird.id


def test_explicit_special_ability_override():
    state = apply_routed_observations(
        make_world(),
        [entity("black")],
        settled=True,
        standard_rules=False,
        ability_overrides={
            BirdSpecies.BOMB: BirdAbility.SHOCKWAVE,
        },
    )

    assert state.loaded_bird is not None
    assert state.loaded_bird.ability.ability == BirdAbility.SHOCKWAVE
    assert state.loaded_bird.ability_state == AbilityState.READY
