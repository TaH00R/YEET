import pytest

from yeet.physics.area_damage import (
    AreaDamageConfig,
    estimate_area_damage,
    resistance_for,
)
from yeet.physics.support_graph import build_support_graph
from yeet.world.abilities import BirdAbility
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    Pig,
    PigVariant,
)
from yeet.world.geometry import BoundingBox

CONFIG = AreaDamageConfig(
    explosion_budget=20000.0,
    shockwave_budget=15000.0,
)


def observation(identifier, x):
    bbox = BoundingBox(x, 80, 10, 10)

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        1.0,
    )


def pig(identifier, variant=PigVariant.SMALL):
    return Pig(
        observation(identifier, identifier * 30),
        variant,
    )


def block(identifier, material):
    return Block(
        observation(identifier, identifier * 30),
        material,
    )


def evaluate(
    pigs=(),
    blocks=(),
    influences=(),
    ability=BirdAbility.EXPLODE,
    config=CONFIG,
    excluded=frozenset(),
):
    graph = build_support_graph(
        blocks,
        pigs,
        ground_y=90,
    )

    return estimate_area_damage(
        graph,
        ability,
        influences,
        config,
        excluded=excluded,
    )


def test_single_target():
    result = evaluate(
        pigs=(pig(1),),
        influences=((1, 1.0),),
    )

    assert len(result.targets) == 1
    assert result.allocated_damage == pytest.approx(20000.0)
    assert result.targets[0].threshold_exceeded


def test_distance_attenuation():
    result = evaluate(
        pigs=(pig(1),),
        influences=((1, 0.25),),
    )

    assert result.allocated_damage == pytest.approx(5000.0)
    assert result.remaining_budget == pytest.approx(15000.0)


def test_budget_conservation():
    result = evaluate(
        pigs=tuple(pig(identifier) for identifier in range(1, 11)),
        influences=tuple((identifier, 1.0) for identifier in range(1, 11)),
    )

    assert result.allocated_damage == pytest.approx(result.budget)


def test_relative_influence():
    result = evaluate(
        pigs=(pig(1), pig(2)),
        influences=((1, 1.0), (2, 0.5)),
    )

    assert result.targets[0].allocated_damage == pytest.approx(
        result.targets[1].allocated_damage * 2
    )


def test_material_resistance():
    wood = block(1, Material.WOOD)
    stone = block(2, Material.STONE)
    ice = block(3, Material.ICE)

    assert resistance_for(ice) < resistance_for(wood)
    assert resistance_for(wood) < resistance_for(stone)


def test_pig_variant_resistance():
    small = pig(1, PigVariant.SMALL)
    helmeted = pig(2, PigVariant.HELMETED)

    assert resistance_for(small) < resistance_for(helmeted)


def test_indestructible_terrain():
    result = evaluate(
        blocks=(block(1, Material.TERRAIN),),
        influences=((1, 1.0),),
    )

    assert not result.targets
    assert result.allocated_damage == 0.0


def test_excluded_target_not_rewarded():
    result = evaluate(
        pigs=(pig(1),),
        influences=((1, 1.0),),
        excluded=frozenset({1}),
    )

    assert result.allocated_damage > 0
    assert result.estimated_pig_credit == 0.0


def test_credit_bounded_per_target():
    result = evaluate(
        pigs=(pig(1), pig(2)),
        influences=((1, 1.0), (2, 1.0)),
    )

    assert result.estimated_pig_credit <= 2.0


def test_shockwave_budget():
    result = evaluate(
        pigs=(pig(1),),
        influences=((1, 1.0),),
        ability=BirdAbility.SHOCKWAVE,
    )

    assert result.budget == 15000.0


def test_default_config_disables_damage():
    result = evaluate(
        pigs=(pig(1),),
        influences=((1, 1.0),),
        config=AreaDamageConfig(),
    )

    assert not result.targets
    assert result.allocated_damage == 0.0


def test_other_area_abilities_do_not_invent_damage():
    result = evaluate(
        pigs=(pig(1),),
        influences=((1, 1.0),),
        ability=BirdAbility.BUBBLE_LIFT,
    )

    assert result.budget == 0.0
    assert not result.targets


def test_duplicate_target_rejected():
    with pytest.raises(ValueError):
        evaluate(
            pigs=(pig(1),),
            influences=((1, 0.5), (1, 1.0)),
        )


def test_unknown_target_rejected():
    with pytest.raises(ValueError):
        evaluate(
            influences=((99, 1.0),),
        )


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan")],
)
def test_invalid_influence(value):
    with pytest.raises(ValueError):
        evaluate(
            pigs=(pig(1),),
            influences=((1, value),),
        )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("explosion_budget", -1.0),
        ("shockwave_budget", float("inf")),
    ],
)
def test_invalid_budget(parameter, value):
    with pytest.raises(ValueError):
        AreaDamageConfig(**{parameter: value})
