import pytest

from yeet.physics.collision import CollisionBox, CollisionScene
from yeet.physics.projectile import Projectile
from yeet.physics.support_graph import build_support_graph
from yeet.planning.candidate import ShotCandidate
from yeet.planning.evaluation import evaluate_shot
from yeet.planning.path_risk import (
    PathRiskConfig,
    breakable_blocks,
    grazes_obstacle,
    penetrated_blocks,
    without_blocks,
)
from yeet.world.abilities import BirdSpecies
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
)
from yeet.world.geometry import BoundingBox, Point

FLIGHT = Projectile(Point(0, 0), Point(100, 0), 0.001)
RADIUS = 7


def box(identifier, left, bottom, width, height):
    return CollisionBox(
        str(identifier),
        Point(left, bottom),
        Point(left + width, bottom + height),
    )


def block(identifier, material):
    bbox = BoundingBox(100, 100, 12, 80)

    return Block(
        EntityObservation(identifier, bbox.center, bbox, 0.9),
        material=material,
        shape=ObjectShape.RECTANGLE,
        rotation=0.0,
    )


@pytest.mark.parametrize(("gap", "grazing"), [(6, True), (10, True), (22, False)])
def test_column_clearance(gap, grazing):
    scene = CollisionScene((box(1, 200, -RADIUS - gap - 100, 40, 100),), RADIUS)

    assert grazes_obstacle(FLIGHT, scene, 6.0) is grazing


def test_obstacle_beside_target_is_not_grazing():
    scene = CollisionScene((box(1, 580, -115, 40, 100),), RADIUS)

    assert not grazes_obstacle(FLIGHT, scene, 6.0)


def test_thin_ice_is_penetrated_but_roof_is_not():
    pillar = (box(1, 500, -40, 12, 87), box(2, 512, -40, 12, 87))
    roof = (*pillar, box(3, 540, -12, 25, 25))
    breakable = frozenset({1, 2, 3})

    assert penetrated_blocks(
        FLIGHT, CollisionScene(pillar, RADIUS), 6.0, breakable
    ) == {1, 2}
    assert not penetrated_blocks(FLIGHT, CollisionScene(roof, RADIUS), 6.0, breakable)


def test_unbreakable_and_missed_blocks_are_not_penetrated():
    scene = CollisionScene((box(1, 500, -40, 12, 87), box(2, 500, 200, 12, 20)), RADIUS)

    assert not penetrated_blocks(FLIGHT, scene, 6.0, frozenset({2}))
    assert [item.identifier for item in without_blocks(scene, {1}).obstacles] == ["2"]


def test_blues_break_only_ice():
    blocks = (block(1, Material.ICE), block(2, Material.WOOD), block(3, Material.STONE))

    assert breakable_blocks(BirdSpecies.BLUES, blocks) == {1}
    assert not breakable_blocks(BirdSpecies.RED, blocks)


def test_grazing_shot_ranks_below_clear_shot():
    bbox = BoundingBox(100, 460, 40, 40)
    graph = build_support_graph(
        [], [Pig(EntityObservation(5, bbox.center, bbox, 0.9))], ground_y=500
    )

    def utility(grazing):
        candidate = ShotCandidate(1, 50, 60, 10, 500, 3.0, 5, grazing=grazing)

        return evaluate_shot(graph, candidate, 500, 100).utility

    assert 0 < utility(True) < utility(False)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        PathRiskConfig(clearance=-1)


def test_separate_thin_layers_are_not_penetrated():
    layers = (box(1, 200, -40, 10, 87), box(2, 400, -40, 10, 87))

    assert not penetrated_blocks(
        FLIGHT, CollisionScene(layers, RADIUS), 6.0, frozenset({1, 2})
    )


def test_matilda_breaks_only_thin_ice():
    thin = Block(
        EntityObservation(1, Point(50, 5), BoundingBox(0, 0, 100, 10), 0.9),
        Material.ICE,
        ObjectShape.RECTANGLE,
    )
    thick = Block(
        EntityObservation(2, Point(50, 20), BoundingBox(0, 0, 100, 40), 0.9),
        Material.ICE,
        ObjectShape.RECTANGLE,
    )

    assert breakable_blocks(BirdSpecies.MATILDA, (thin, thick)) == {1}
    assert breakable_blocks(BirdSpecies.BLUES, (thin, thick)) == {1, 2}
