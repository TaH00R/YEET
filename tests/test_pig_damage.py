from dataclasses import replace

from yeet.physics.falling import predict_falling_impact
from yeet.physics.pig_damage import (
    PIG_PROPERTIES,
    predict_pig_damage,
)
from yeet.physics.secondary_damage import (
    predict_secondary_damage,
)
from yeet.physics.support_graph import build_support_graph
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
    PigVariant,
)
from yeet.world.geometry import BoundingBox


def make_observation(identifier, x, y, width, height):
    bbox = BoundingBox(x, y, width, height)

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        1.0,
    )


def make_pig(
    variant=PigVariant.MEDIUM,
):
    return Pig(
        observation=make_observation(1, 0, 100, 10, 10),
        variant=variant,
    )


def test_all_pig_variants_supported():
    assert set(PIG_PROPERTIES) == set(PigVariant)


def test_zero_impact():
    result = predict_pig_damage(
        make_pig(),
        1,
        0,
    )

    assert result.damage_ratio == 0
    assert not result.eliminated


def test_weak_pig_impact():
    result = predict_pig_damage(
        make_pig(),
        1,
        50,
    )

    assert not result.eliminated


def test_strong_pig_impact():
    result = predict_pig_damage(
        make_pig(),
        1,
        500,
    )

    assert result.eliminated


def test_helmet_resistance():
    medium = make_pig()

    helmeted = replace(
        medium,
        variant=PigVariant.HELMETED,
    )

    first = predict_pig_damage(
        medium,
        1,
        200,
    )

    second = predict_pig_damage(
        helmeted,
        1,
        200,
    )

    assert first.eliminated
    assert not second.eliminated
    assert first.damage_ratio > second.damage_ratio


def test_falling_block_eliminates_pig():
    pig = make_pig()

    block = Block(
        observation=make_observation(2, 0, 0, 10, 10),
        material=Material.STONE,
        shape=ObjectShape.RECTANGLE,
    )

    graph = build_support_graph(
        [block],
        [pig],
        ground_y=110,
    )

    impact = predict_falling_impact(
        graph,
        2,
        {1},
        110,
        233.456866,
    )

    result = predict_secondary_damage(
        graph,
        impact,
    )

    assert impact.target_id == 1
    assert result.pig_damage is not None
    assert result.eliminated
    assert not result.destroyed
    assert result.target_removed
