from types import SimpleNamespace

import pytest

from yeet.physics.simulation_adapter import (
    PROJECTILE_ID,
    build_shot_world,
    build_simulation_scene,
    entity_to_body,
    projectile_body,
    relative_position,
)
from yeet.physics.simulation_config import SimulationConfig
from yeet.physics.vector import Vec2
from yeet.planning.candidate import ShotCandidate
from yeet.planning.dynamic_ranking import (
    DynamicRankingConfig,
    dynamic_utility,
    rerank_dynamic,
    select_shortlist,
    shot_duration,
)
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
    PigVariant,
)
from yeet.world.geometry import BoundingBox, Point


class LaunchModel:
    def predict(self, pullback):
        return Point(
            pullback.x * 10,
            pullback.y * 10,
        )


class PositionModel:
    def predict(self, pullback):
        return Point(0, 0)


def observation(identifier, x, y, w=10, h=10):
    bbox = BoundingBox(x, y, w, h)

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        1.0,
    )


def pig(identifier=2):
    return Pig(
        observation=observation(
            identifier,
            145,
            95,
        ),
        variant=PigVariant.MEDIUM,
    )


def block(identifier=3, material=Material.WOOD):
    return Block(
        observation=observation(
            identifier,
            185,
            95,
        ),
        material=material,
        shape=ObjectShape.RECTANGLE,
    )


def state(pigs=None):
    return SimpleNamespace(
        slingshot=SimpleNamespace(
            anchor=Point(100, 100),
        ),
        frame_size=SimpleNamespace(
            width=500,
            height=300,
        ),
        pigs=(pig(),) if pigs is None else pigs,
    )


def candidate(
    identifier=1,
    distance=50,
    angle=0,
    target=2,
    flight_time=0.1,
):
    return ShotCandidate(
        candidate_id=identifier,
        pullback_distance=distance,
        pullback_angle=angle,
        projectile_mass=10,
        impact_speed=500,
        flight_time=flight_time,
        target_id=target,
    )


def evaluation(
    identifier=1,
    distance=50,
    angle=0,
    target=2,
    utility=1000,
):
    return SimpleNamespace(
        candidate=candidate(
            identifier,
            distance,
            angle,
            target,
        ),
        utility=utility,
    )


def test_relative_coordinates():
    assert relative_position(
        Point(120, 80),
        Point(100, 100),
    ) == Vec2(20, 20)


def test_pig_adapter():
    body = entity_to_body(
        pig(),
        Point(100, 100),
    )

    assert body.position == Vec2(50, 0)
    assert body.radius == 5
    assert body.mass > 0
    assert not body.static


def test_wood_adapter():
    body = entity_to_body(
        block(),
        Point(100, 100),
    )

    assert body.position == Vec2(90, 0)
    assert body.width == 10
    assert body.height == 10
    assert not body.static


def test_terrain_adapter():
    body = entity_to_body(
        block(material=Material.TERRAIN),
        Point(100, 100),
    )

    assert body.static


def test_material_mass():
    wood = entity_to_body(
        block(material=Material.WOOD),
        Point(100, 100),
    )

    stone = entity_to_body(
        block(material=Material.STONE),
        Point(100, 100),
    )

    assert stone.mass > wood.mass


def test_scene_entities():
    scene = build_simulation_scene(
        state(),
        (block(),),
        200,
    )

    assert scene.pig_ids == {2}
    assert scene.block_ids == {3}
    assert len(scene.bodies) == 3


def test_missing_slingshot():
    item = state()
    item.slingshot = None

    with pytest.raises(ValueError):
        build_simulation_scene(
            item,
            (),
            200,
        )


def test_projectile_adapter():
    body = projectile_body(
        candidate(),
        LaunchModel(),
        PositionModel(),
        5,
    )

    assert body.identifier == PROJECTILE_ID
    assert body.position == Vec2()
    assert body.velocity == Vec2(500, 0)
    assert body.mass == 10


def test_projectile_angle():
    body = projectile_body(
        candidate(angle=45),
        LaunchModel(),
        PositionModel(),
        5,
    )

    assert body.velocity.x == pytest.approx(body.velocity.y)


def test_independent_worlds():
    scene = build_simulation_scene(
        state(),
        (),
        200,
    )

    configuration = SimulationConfig(gravity=0)

    first = build_shot_world(
        scene,
        candidate(),
        LaunchModel(),
        PositionModel(),
        5,
        configuration,
    )

    second = scene.create_world(configuration)

    assert len(first.bodies) == 3
    assert len(second.bodies) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shortlist_size": 0},
        {"dynamic_weight": -1},
        {"dynamic_weight": 2},
        {"maximum_duration": 0},
        {"aftermath_seconds": -1},
        {"distance_separation": 0},
        {"angle_separation": 0},
        {"completion_bonus": -1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        DynamicRankingConfig(**kwargs)


def test_shortlist_budget():
    items = tuple(
        evaluation(
            identifier=index,
            target=index,
        )
        for index in range(10)
    )

    result = select_shortlist(
        items,
        DynamicRankingConfig(shortlist_size=3),
    )

    assert len(result) == 3


def test_shortlist_target_diversity():
    items = (
        evaluation(1, target=2, utility=1000),
        evaluation(2, target=2, utility=900),
        evaluation(3, target=3, utility=500),
    )

    result = select_shortlist(
        items,
        DynamicRankingConfig(shortlist_size=2),
    )

    assert {item.candidate.target_id for item in result} == {2, 3}


def test_duplicate_candidates():
    items = (
        evaluation(1, distance=50, angle=20),
        evaluation(2, distance=51, angle=20.5),
        evaluation(3, distance=60, angle=30),
    )

    result = select_shortlist(
        items,
        DynamicRankingConfig(),
    )

    assert len(result) == 2


def test_missing_target_skipped():
    assert (
        select_shortlist(
            (evaluation(target=None),),
            DynamicRankingConfig(),
        )
        == ()
    )


def test_duration_cap():
    assert (
        shot_duration(
            candidate(flight_time=20),
            DynamicRankingConfig(),
        )
        == 6
    )


def test_partial_completion_reward():
    reward, utility = dynamic_utility(
        {2},
        {3},
        {2, 4},
        1,
        DynamicRankingConfig(),
    )

    assert reward == 5500
    assert utility == 5475


def test_completion_bonus():
    reward, utility = dynamic_utility(
        {2},
        set(),
        {2},
        1,
        DynamicRankingConfig(),
    )

    assert reward == 5000
    assert utility == 14975


def test_dynamic_ranking_prefers_successful_shot():
    scene = build_simulation_scene(
        state(),
        (),
        200,
    )

    items = (
        evaluation(
            identifier=1,
            angle=90,
            utility=1000,
        ),
        evaluation(
            identifier=2,
            angle=0,
            utility=500,
        ),
    )

    result = rerank_dynamic(
        scene,
        items,
        LaunchModel(),
        PositionModel(),
        5,
        gravity=0,
        config=DynamicRankingConfig(
            shortlist_size=2,
            dynamic_weight=1,
        ),
    )

    assert result.best.candidate.candidate_id == 2

    assert result.best.eliminated_pigs == {2}

    assert not result.baseline_removed

    assert result.best.reliable


def test_dynamic_ranking_preserves_scene():
    scene = build_simulation_scene(
        state(),
        (),
        200,
    )

    original = tuple(body.position for body in scene.bodies)

    rerank_dynamic(
        scene,
        (evaluation(),),
        LaunchModel(),
        PositionModel(),
        5,
        gravity=0,
    )

    assert tuple(body.position for body in scene.bodies) == original


def test_empty_ranking():
    scene = build_simulation_scene(
        state(),
        (),
        200,
    )

    result = rerank_dynamic(
        scene,
        (),
        LaunchModel(),
        PositionModel(),
        5,
    )

    assert result.best is None
    assert result.evaluations == ()


def test_ranking_serialization():
    scene = build_simulation_scene(
        state(),
        (),
        200,
    )

    result = rerank_dynamic(
        scene,
        (evaluation(),),
        LaunchModel(),
        PositionModel(),
        5,
        gravity=0,
    )

    report = result.to_dict()

    assert report["evaluations"][0]["eliminated_pigs"] == [2]
    assert report["evaluations"][0]["reliable"]
