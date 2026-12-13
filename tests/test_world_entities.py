from dataclasses import FrozenInstanceError, replace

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
from yeet.world.geometry import BoundingBox, Point


@pytest.fixture
def observation():
    return EntityObservation(
        id=1,
        center=Point(110, 110),
        bbox=BoundingBox(100, 100, 20, 20),
        score=0.85,
    )


@pytest.fixture
def bird(observation):
    return Bird(
        observation=observation,
        species=BirdSpecies.CHUCK,
        ability=default_ability(BirdSpecies.CHUCK),
        ability_state=AbilityState.READY,
        status=BirdStatus.LOADED,
    )


@pytest.fixture
def slingshot():
    return Slingshot(
        bbox=BoundingBox(490, 752, 42, 90),
        anchor=Point(511, 738.5),
        scale=1.0,
        score=0.88,
        method="silhouette",
    )


def test_observation_properties(observation):
    assert observation.id == 1
    assert observation.center == Point(110, 110)
    assert observation.score == 0.85


def test_observation_immutable(observation):
    with pytest.raises(FrozenInstanceError):
        observation.score = 0.5


@pytest.mark.parametrize(
    "entity_id",
    [0, -1, True, 1.5],
)
def test_invalid_entity_id(entity_id):
    with pytest.raises(ValueError):
        EntityObservation(
            id=entity_id,
            center=Point(110, 110),
            bbox=BoundingBox(100, 100, 20, 20),
            score=0.85,
        )


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_observation_score(score):
    with pytest.raises(ValueError):
        EntityObservation(
            id=1,
            center=Point(110, 110),
            bbox=BoundingBox(100, 100, 20, 20),
            score=score,
        )


def test_center_outside_bbox():
    with pytest.raises(ValueError):
        EntityObservation(
            id=1,
            center=Point(500, 500),
            bbox=BoundingBox(100, 100, 20, 20),
            score=0.85,
        )


def test_bird_properties(bird):
    assert bird.id == 1
    assert bird.center == Point(110, 110)
    assert bird.bbox == BoundingBox(100, 100, 20, 20)
    assert bird.score == 0.85
    assert bird.is_loaded


def test_loaded_bird_cannot_activate(bird):
    assert not bird.can_activate


def test_in_flight_bird_can_activate(bird):
    flying = replace(
        bird,
        status=BirdStatus.IN_FLIGHT,
    )

    assert flying.can_activate


@pytest.mark.parametrize(
    "state",
    [
        AbilityState.UNKNOWN,
        AbilityState.UNAVAILABLE,
        AbilityState.ACTIVATED,
        AbilityState.SPENT,
    ],
)
def test_unavailable_ability(bird, state):
    flying = replace(
        bird,
        status=BirdStatus.IN_FLIGHT,
        ability_state=state,
    )

    assert not flying.can_activate


def test_waiting_bird(bird):
    waiting = replace(
        bird,
        status=BirdStatus.WAITING,
    )

    assert not waiting.is_loaded
    assert not waiting.can_activate


def test_red_without_ability(observation):
    red = Bird(
        observation=observation,
        species=BirdSpecies.RED,
        ability=default_ability(BirdSpecies.RED),
        ability_state=AbilityState.UNAVAILABLE,
        status=BirdStatus.IN_FLIGHT,
    )

    assert not red.can_activate


def test_invalid_inactive_ability_state(observation):
    with pytest.raises(ValueError):
        Bird(
            observation=observation,
            species=BirdSpecies.RED,
            ability=default_ability(BirdSpecies.RED),
            ability_state=AbilityState.READY,
        )


def test_special_red(observation):
    red = Bird(
        observation=observation,
        species=BirdSpecies.RED,
        ability=resolve_ability(
            BirdSpecies.RED,
            BirdAbility.TARGETED_DASH,
        ),
        ability_state=AbilityState.READY,
        status=BirdStatus.IN_FLIGHT,
    )

    assert red.species == BirdSpecies.RED
    assert red.can_activate


def test_unknown_bird(observation):
    bird = Bird(
        observation=observation,
        species=BirdSpecies.UNKNOWN,
        ability=default_ability(BirdSpecies.UNKNOWN),
    )

    assert bird.ability_state == AbilityState.UNKNOWN
    assert not bird.can_activate


def test_bird_snapshot_immutable(bird):
    updated = replace(
        bird,
        status=BirdStatus.IN_FLIGHT,
    )

    assert bird.status == BirdStatus.LOADED
    assert updated.status == BirdStatus.IN_FLIGHT


def test_pig_default(observation):
    pig = Pig(observation)

    assert pig.variant == PigVariant.UNKNOWN
    assert pig.id == observation.id
    assert pig.center == observation.center
    assert pig.bbox == observation.bbox
    assert pig.score == observation.score


def test_helmeted_pig(observation):
    pig = Pig(
        observation,
        PigVariant.HELMETED,
    )

    assert pig.variant == PigVariant.HELMETED


def test_block_defaults(observation):
    block = Block(observation)

    assert block.material == Material.UNKNOWN
    assert block.shape == ObjectShape.UNKNOWN
    assert block.rotation is None


def test_wooden_block(observation):
    block = Block(
        observation=observation,
        material=Material.WOOD,
        shape=ObjectShape.RECTANGLE,
        rotation=0.0,
    )

    assert block.material == Material.WOOD
    assert block.shape == ObjectShape.RECTANGLE
    assert block.rotation == 0.0
    assert block.id == observation.id
    assert block.center == observation.center


@pytest.mark.parametrize(
    "rotation",
    [float("nan"), float("inf")],
)
def test_invalid_rotation(observation, rotation):
    with pytest.raises(ValueError):
        Block(
            observation=observation,
            rotation=rotation,
        )


def test_slingshot_properties(slingshot):
    assert slingshot.anchor == Point(511, 738.5)
    assert slingshot.scale == 1
    assert slingshot.method == "silhouette"
    assert not slingshot.reused


def test_slingshot_relative_position(slingshot):
    relative = slingshot.relative_position(Point(1147.24, 679.69))

    assert relative.as_tuple() == pytest.approx((636.24, 58.81))


def test_slingshot_screen_position(slingshot):
    screen = slingshot.screen_position(Point(636.24, 58.81))

    assert screen.as_tuple() == pytest.approx((1147.24, 679.69))


def test_reused_slingshot(slingshot):
    cached = replace(
        slingshot,
        reused=True,
    )

    assert cached.reused
    assert not slingshot.reused
    assert cached.anchor == slingshot.anchor


@pytest.mark.parametrize(
    "scale",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_slingshot_scale(slingshot, scale):
    with pytest.raises(ValueError):
        replace(slingshot, scale=scale)


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("nan")],
)
def test_invalid_slingshot_score(slingshot, score):
    with pytest.raises(ValueError):
        replace(slingshot, score=score)


@pytest.mark.parametrize("method", ["", " ", "\t"])
def test_invalid_slingshot_method(slingshot, method):
    with pytest.raises(ValueError):
        replace(slingshot, method=method)


@pytest.mark.parametrize("method", [None, 123, True, []])
def test_invalid_slingshot_method_type(slingshot, method):
    with pytest.raises(TypeError):
        replace(slingshot, method=method)
