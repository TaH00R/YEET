import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from play_level import estimate_ground

from yeet.physics.ability_prediction import predict_ability
from yeet.physics.projectile import Projectile
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_evaluation import evaluate_ability
from yeet.world.abilities import BirdAbility
from yeet.world.entities import EntityObservation, Pig
from yeet.world.geometry import BoundingBox, Point, SlingshotCoordinates


def entity(x, y, width, height):
    return SimpleNamespace(bbox=BoundingBox(x, y, width, height))


def scene(*pigs, blocks=()):
    return SimpleNamespace(
        slingshot=entity(457, 678, 34, 74),
        pigs=pigs,
        blocks=blocks,
        frame_size=SimpleNamespace(height=1053),
    )


def test_raised_slingshot_does_not_raise_the_ground():
    state = scene(entity(990, 782, 51, 48), blocks=(entity(870, 700, 20, 127),))

    assert estimate_ground(state) == 830


def test_elevated_targets_keep_the_slingshot_ground():
    assert estimate_ground(scene(entity(990, 600, 50, 50))) == 752


def test_objects_beside_the_slingshot_are_ignored():
    assert estimate_ground(scene(blocks=(entity(390, 752, 90, 80),))) == 752


def split(full_split_mass, ground_y, activation=1.4):
    bbox = BoundingBox(1202, 950, 69, 62)
    pig = Pig(EntityObservation(1, bbox.center, bbox, 0.9))
    projectile = Projectile(Point(0, 0), Point(181.6, 379.4), 233.46)

    return evaluate_ability(
        predict_ability(projectile, BirdAbility.SPLIT, activation),
        build_support_graph((), (pig,), ground_y=ground_y),
        SlingshotCoordinates(origin=Point(577.0, 819.0), scale=1.0),
        ground_y=ground_y,
        projectile_mass=1.6,
        radius=7.5,
        full_split_mass=full_split_mass,
    )


def test_split_birds_reach_the_pig_and_combine():
    assert split(True, 1012).eliminated_pigs == {1}


def test_split_with_shared_mass_does_not_eliminate():
    result = split(False, 1012)

    assert result.impacts
    assert not result.eliminated_pigs


def test_high_ground_hides_every_split_impact():
    assert not split(True, 917).impacts


def test_full_mass_is_opt_in():
    assert split(False, 1012).impacts[0].mass == pytest.approx(1.6 / 3)
