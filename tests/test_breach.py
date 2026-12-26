from dataclasses import replace
from math import inf

import pytest

from yeet.physics.projectile import Projectile
from yeet.planning.breach import (
    DEFAULT_BREACH_CONFIG,
    BreachField,
    breach_bonus,
)
from yeet.world.abilities import BirdSpecies
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
)
from yeet.world.geometry import BoundingBox, Point, SlingshotCoordinates

COORDINATES = SlingshotCoordinates(origin=Point(0, 300), scale=1.0)
FLAT = Projectile(Point(0, 20), Point(450, 0), 1.0)


def observation(identifier, x, y, width, height):
    box = BoundingBox(x, y, width, height)

    return EntityObservation(identifier, box.center, box, 1.0)


def block(identifier, x, width=10, material=Material.WOOD):
    return Block(
        observation(identifier, x, 240, width, 60), material, ObjectShape.RECTANGLE
    )


PIG = Pig(observation(100, 400, 260, 40, 40))


def field(*blocks, **kwargs):
    return BreachField([*blocks, PIG], COORDINATES, 8.0, **kwargs)


def test_open_path_costs_nothing():
    assert field().cost(FLAT) == 0
    assert breach_bonus(0) == DEFAULT_BREACH_CONFIG.bonus


def test_cost_grows_with_every_wall():
    one = field(block(1, 300)).cost(FLAT)
    two = field(block(1, 300), block(2, 340)).cost(FLAT)

    assert 0 < one < two
    assert breach_bonus(one) > breach_bonus(two) > 0


def test_blocks_behind_the_pig_are_ignored():
    assert field(block(1, 460)).cost(FLAT) == 0


def test_stone_resists_more_than_ice():
    stone = field(block(1, 300, material=Material.STONE)).cost(FLAT)
    ice = field(block(1, 300, material=Material.ICE)).cost(FLAT)

    assert stone > ice


def test_dash_speed_lowers_the_cost():
    walled = field(block(1, 300))
    fast = replace(FLAT, velocity=Point(690, 0))

    assert walled.cost(fast) < walled.cost(FLAT) / 2


def test_species_strengths_are_used():
    ice = block(1, 300, material=Material.ICE)

    assert field(ice, species=BirdSpecies.BLUES).cost(FLAT) < field(ice).cost(FLAT)


def test_terrain_is_never_breached():
    assert field(block(1, 300), indestructible=frozenset({1})).cost(FLAT) == inf
    assert breach_bonus(inf) == 0


def test_path_missing_every_pig_has_no_value():
    high = replace(FLAT, origin=Point(0, 400))

    assert field().cost(high) == inf


@pytest.mark.parametrize("bad", [{"cell": 0}, {"bonus": -1}, {"max_proposals": 0}])
def test_invalid_configuration(bad):
    with pytest.raises(ValueError):
        replace(DEFAULT_BREACH_CONFIG, **bad)
