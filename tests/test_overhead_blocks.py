import pytest

from yeet.planning.world_planner import (
    WorldPlannerConfig,
    connected_overhead,
    select_blocks,
)
from yeet.vision.routed_recovery import exclude_pig_blocks
from yeet.world.abilities import BirdSpecies, default_ability
from yeet.world.entities import (
    Bird,
    BirdStatus,
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
    Slingshot,
)
from yeet.world.geometry import BoundingBox, FrameSize, Point
from yeet.world.state import (
    ObservationCoverage,
    PerceptionCoverage,
    WorldPhase,
    WorldState,
)


def observation(identifier, x, y, width, height):
    bbox = BoundingBox(x, y, width, height)

    return EntityObservation(identifier, bbox.center, bbox, 0.9)


def block(identifier, x, y, width, height):
    return Block(
        observation=observation(identifier, x, y, width, height),
        material=Material.ICE,
        shape=ObjectShape.RECTANGLE,
        rotation=0.0,
    )


def test_roof_is_reached_through_supports():
    post = block(1, 100, 300, 20, 100)
    beam = block(2, 90, 280, 120, 18)
    cap = block(3, 140, 250, 30, 28)
    floating = block(4, 140, 100, 30, 20)

    connected = connected_overhead([post], [floating, cap, beam], 5)

    assert [item.id for item in connected] == [2, 3]


def test_horizontally_separate_block_is_not_connected():
    assert not connected_overhead(
        [block(1, 100, 300, 20, 100)],
        [block(2, 200, 280, 40, 18)],
        5,
    )


def test_invalid_support_gap():
    with pytest.raises(ValueError):
        WorldPlannerConfig(support_gap_ratio=-0.1)


def test_helmet_is_not_a_block():
    pig = Pig(observation(9, 100, 100, 46, 42))
    helmet = block(1, 106, 108, 34, 13)
    support = block(2, 98, 140, 50, 20)

    assert exclude_pig_blocks((helmet, support), (pig,)) == (support,)


def test_obstacle_before_distant_pigs_is_kept():
    state = WorldState(
        frame_id=1,
        timestamp=0.0,
        frame_size=FrameSize(1840, 1053),
        phase=WorldPhase.PLAYING,
        pigs=(Pig(observation(9, 1240, 766, 46, 42)),),
        blocks=(
            block(1, 860, 700, 40, 130),
            block(2, 1230, 810, 60, 20),
            block(3, 300, 700, 40, 130),
            block(4, 1700, 700, 40, 130),
            block(5, 488, 660, 10, 8),
            block(6, 478, 662, 10, 8),
        ),
        slingshot=Slingshot(
            BoundingBox(457, 678, 34, 74),
            Point(474, 673),
            0.82,
            0.9,
            "test",
        ),
        birds=(
            Bird(
                observation(20, 462, 650, 38, 42),
                BirdSpecies.MATILDA,
                default_ability(BirdSpecies.MATILDA),
                status=BirdStatus.LOADED,
            ),
        ),
        coverage=PerceptionCoverage(
            birds=ObservationCoverage.PARTIAL,
            pigs=ObservationCoverage.PARTIAL,
            blocks=ObservationCoverage.PARTIAL,
        ),
    )

    selected = select_blocks(state, WorldPlannerConfig())

    assert {item.id for item in selected} == {1, 2}
