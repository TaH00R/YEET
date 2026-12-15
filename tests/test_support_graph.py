import pytest

from yeet.physics.destruction import simulate_destruction
from yeet.physics.falling import predict_falling_impact
from yeet.physics.loaded_collapse import (
    predict_loaded_collapse,
)
from yeet.physics.secondary_damage import (
    predict_secondary_damage,
)
from yeet.physics.stability import (
    evaluate_stability,
    incremental_collapse,
    predict_collapse,
)
from yeet.physics.structural_analysis import (
    analyze_removal,
    rank_stability_targets,
    rank_structural_targets,
)
from yeet.physics.structural_load import (
    analyze_loads,
    entity_mass,
)
from yeet.physics.support_graph import (
    build_support_graph,
    provides_support,
)
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
)
from yeet.world.geometry import BoundingBox


def make_observation(identifier, x, y, width, height):
    bbox = BoundingBox(x, y, width, height)

    return EntityObservation(
        id=identifier,
        center=bbox.center,
        bbox=bbox,
        score=1.0,
    )


def make_block(identifier, x, y, width, height):
    return Block(
        observation=make_observation(identifier, x, y, width, height),
        material=Material.WOOD,
        shape=ObjectShape.RECTANGLE,
    )


def make_pig(identifier, x, y):
    return Pig(observation=make_observation(identifier, x, y, 20, 20))


def test_vertical_support():
    lower = BoundingBox(0, 100, 20, 50)
    upper = BoundingBox(0, 80, 20, 20)

    assert provides_support(lower, upper)
    assert not provides_support(upper, lower)


def test_horizontal_separation():
    lower = BoundingBox(0, 100, 20, 50)
    upper = BoundingBox(100, 80, 20, 20)

    assert not provides_support(lower, upper)


def test_single_pillar_collapse():
    pillar = make_block(1, 0, 100, 30, 100)
    platform = make_block(2, -20, 80, 70, 20)
    pig = make_pig(3, 0, 60)

    graph = build_support_graph(
        [pillar, platform],
        [pig],
        ground_y=200,
    )

    assert graph.grounded == frozenset({1})
    assert graph.supports[1] == frozenset({2})
    assert graph.supports[2] == frozenset({3})
    assert graph.reachable() == frozenset({1, 2, 3})

    result = analyze_removal(graph, 1)

    assert result.unsupported_blocks == frozenset({2})
    assert result.unsupported_pigs == frozenset({3})
    assert result.structural_value == 11


def test_redundant_supports():
    left = make_block(1, 0, 100, 20, 100)
    right = make_block(2, 80, 100, 20, 100)
    platform = make_block(3, 0, 80, 100, 20)
    pig = make_pig(4, 40, 60)

    graph = build_support_graph(
        [left, right, platform],
        [pig],
        ground_y=200,
    )

    assert graph.supported_by[3] == frozenset({1, 2})
    assert graph.unsupported_after_removal({1}) == frozenset()
    assert graph.unsupported_after_removal({2}) == frozenset()

    assert graph.unsupported_after_removal({1, 2}) == frozenset({3, 4})


def test_existing_unsupported_objects():
    grounded = make_block(1, 0, 100, 20, 100)
    floating = make_block(2, 100, 20, 20, 20)

    graph = build_support_graph(
        [grounded, floating],
        [],
        ground_y=200,
    )

    assert graph.reachable() == frozenset({1})

    assert graph.unsupported_after_removal({1}) == frozenset()


def test_target_ranking():
    bottom = make_block(1, 0, 150, 30, 50)
    middle = make_block(2, 0, 100, 30, 50)
    top = make_block(3, 0, 80, 30, 20)
    pig = make_pig(4, 0, 60)

    graph = build_support_graph(
        [bottom, middle, top],
        [pig],
        ground_y=200,
    )

    ranked = rank_structural_targets(graph)

    assert [result.target_id for result in ranked] == [1, 2, 3]

    assert [result.structural_value for result in ranked] == [12, 11, 10]


def test_empty_structure():
    graph = build_support_graph(
        [],
        [],
        ground_y=200,
    )

    assert graph.reachable() == frozenset()
    assert rank_structural_targets(graph) == ()


def test_balanced_platform():
    left = make_block(1, 0, 100, 20, 100)
    right = make_block(2, 80, 100, 20, 100)
    platform = make_block(3, 0, 80, 100, 20)

    graph = build_support_graph(
        [left, right, platform],
        [],
        ground_y=200,
    )

    result = evaluate_stability(
        graph,
        3,
        {1, 2, 3},
    )

    assert result.stable
    assert result.center_of_mass == 50
    assert result.support_region.minimum == 0
    assert result.support_region.maximum == 100


def test_asymmetric_support_toppling():
    left = make_block(1, 0, 100, 20, 100)
    right = make_block(2, 80, 100, 20, 100)
    platform = make_block(3, 0, 80, 100, 20)

    graph = build_support_graph(
        [left, right, platform],
        [],
        ground_y=200,
    )

    result = evaluate_stability(
        graph,
        3,
        {2, 3},
    )

    assert not result.stable
    assert result.support_region.minimum == 80
    assert result.support_region.maximum == 100


def test_centered_single_support():
    pillar = make_block(1, 40, 100, 20, 100)
    platform = make_block(2, 0, 80, 100, 20)

    graph = build_support_graph(
        [pillar, platform],
        [],
        ground_y=200,
    )

    result = predict_collapse(graph)

    assert result.fallen == frozenset()
    assert result.stable == frozenset({1, 2})


def test_cascading_toppling():
    left = make_block(1, 0, 100, 20, 100)
    right = make_block(2, 80, 100, 20, 100)
    platform = make_block(3, 0, 80, 100, 20)
    pig = make_pig(4, 40, 60)

    graph = build_support_graph(
        [left, right, platform],
        [pig],
        ground_y=200,
    )

    assert graph.unsupported_after_removal({1}) == frozenset()

    result = predict_collapse(
        graph,
        {1},
    )

    assert result.fallen == frozenset({3, 4})
    assert result.stable == frozenset({2})
    assert result.waves == (
        frozenset({3}),
        frozenset({4}),
    )
    assert result.cascade_depth == 2


def test_baseline_instability_excluded():
    pillar = make_block(1, 0, 100, 20, 100)
    platform = make_block(2, 0, 80, 100, 20)

    graph = build_support_graph(
        [pillar, platform],
        [],
        ground_y=200,
    )

    assert predict_collapse(graph).fallen == frozenset({2})

    assert (
        incremental_collapse(
            graph,
            {1},
        )
        == frozenset()
    )


def test_stability_target_ranking():
    left = make_block(1, 0, 100, 20, 100)
    right = make_block(2, 80, 100, 20, 100)
    platform = make_block(3, 0, 80, 100, 20)
    pig = make_pig(4, 40, 60)

    graph = build_support_graph(
        [left, right, platform],
        [pig],
        ground_y=200,
    )

    ranked = rank_stability_targets(graph)

    assert [result.target_id for result in ranked] == [1, 2, 3]

    assert [result.structural_value for result in ranked] == [11, 11, 10]


def test_structural_entity_mass():
    block = make_block(1, 0, 100, 10, 10)

    graph = build_support_graph(
        [block],
        [],
        ground_y=110,
    )

    assert entity_mass(graph, 1) == pytest.approx(1)


def test_vertical_load_propagation():
    bottom = make_block(1, 0, 100, 20, 20)
    middle = make_block(2, 0, 80, 20, 20)
    top = make_block(3, 0, 60, 20, 20)

    graph = build_support_graph(
        [bottom, middle, top],
        [],
        ground_y=120,
    )

    result = analyze_loads(graph)

    assert result.entities[3].total_mass == 4
    assert result.entities[2].total_mass == 8
    assert result.entities[1].total_mass == 12
    assert result.entities[1].carried_mass == 8
    assert not result.unstable


def test_symmetric_load_distribution():
    left = make_block(1, 0, 100, 20, 100)
    right = make_block(2, 80, 100, 20, 100)
    platform = make_block(3, 0, 80, 100, 20)

    graph = build_support_graph(
        [left, right, platform],
        [],
        ground_y=200,
    )

    result = analyze_loads(graph)

    assert result.entities[1].carried_mass == pytest.approx(10)
    assert result.entities[2].carried_mass == pytest.approx(10)
    assert not result.unstable


def test_reaction_conservation():
    left = make_block(1, 0, 100, 20, 100)
    right = make_block(2, 80, 100, 20, 100)
    platform = make_block(3, 0, 80, 100, 20)
    upper = make_block(4, 70, 60, 20, 20)

    graph = build_support_graph(
        [left, right, platform, upper],
        [],
        ground_y=200,
    )

    result = analyze_loads(graph)
    platform_load = result.entities[3]

    reactions = platform_load.reactions.values()

    assert sum(load.mass for load in reactions) == pytest.approx(
        platform_load.total_mass
    )

    assert sum(load.moment for load in reactions) == pytest.approx(
        platform_load.total_mass * platform_load.center_of_mass
    )

    assert result.entities[2].carried_mass > result.entities[1].carried_mass


def test_load_induced_toppling():
    pillar = make_block(1, 40, 100, 20, 100)
    platform = make_block(2, 0, 80, 100, 20)
    upper = make_block(3, 70, 0, 30, 80)

    graph = build_support_graph(
        [pillar, platform, upper],
        [],
        ground_y=200,
    )

    unloaded = predict_collapse(graph)

    assert not unloaded.fallen

    analysis = analyze_loads(graph)

    assert not analysis.entities[2].stable
    assert analysis.entities[2].center_of_mass > 60

    loaded = predict_loaded_collapse(graph)

    assert loaded.fallen == frozenset({2, 3})
    assert loaded.stable == frozenset({1})
    assert loaded.cascade_depth == 2


def test_free_fall_to_ground():
    source = make_block(1, 0, 0, 10, 10)

    graph = build_support_graph(
        [source],
        [],
        ground_y=110,
    )

    impact = predict_falling_impact(
        graph,
        1,
        set(),
        110,
        200,
    )

    assert impact.hits_ground
    assert impact.distance == 100
    assert impact.duration == pytest.approx(1)
    assert impact.speed == pytest.approx(200)
    assert impact.kinetic_energy == pytest.approx(20000)


def test_falling_block_hits_nearest_target():
    source = make_block(1, 0, 0, 10, 10)
    first = make_block(2, 0, 50, 10, 10)
    second = make_block(3, 0, 90, 10, 10)

    graph = build_support_graph(
        [source, first, second],
        [],
        ground_y=100,
    )

    impact = predict_falling_impact(
        graph,
        1,
        {2, 3},
        100,
        200,
    )

    assert impact.target_id == 2
    assert impact.distance == 40


def test_falling_block_misses_horizontal_target():
    source = make_block(1, 0, 0, 10, 10)
    target = make_block(2, 20, 50, 10, 10)

    graph = build_support_graph(
        [source, target],
        [],
        ground_y=100,
    )

    impact = predict_falling_impact(
        graph,
        1,
        {2},
        100,
        200,
    )

    assert impact.hits_ground


def test_removed_target_ignored():
    source = make_block(1, 0, 0, 10, 10)
    target = make_block(2, 0, 50, 10, 10)

    graph = build_support_graph(
        [source, target],
        [],
        ground_y=100,
    )

    impact = predict_falling_impact(
        graph,
        1,
        set(),
        100,
        200,
    )

    assert impact.hits_ground
    assert impact.distance == 90


def test_falling_block_destroys_target():
    source = make_block(1, 0, 0, 10, 10)
    target = make_block(2, 0, 1000, 10, 10)

    graph = build_support_graph(
        [source, target],
        [],
        ground_y=1010,
    )

    impact = predict_falling_impact(
        graph,
        1,
        {2},
        1010,
        200,
    )

    result = predict_secondary_damage(
        graph,
        impact,
    )

    assert result.destroyed


def test_ground_impact_no_damage():
    source = make_block(1, 0, 0, 10, 10)

    graph = build_support_graph(
        [source],
        [],
        ground_y=100,
    )

    impact = predict_falling_impact(
        graph,
        1,
        set(),
        100,
        200,
    )

    result = predict_secondary_damage(
        graph,
        impact,
    )

    assert result.damage is None
    assert not result.destroyed


def test_direct_pig_elimination():
    pig = make_pig(1, 0, 100)

    graph = build_support_graph(
        [],
        [pig],
        ground_y=120,
    )

    result = simulate_destruction(graph, 1, 1, 1000, 120, 200)

    assert result.eliminated_pigs == frozenset({1})
    assert result.reward == 5000


def test_weak_impact_no_destruction():
    block = make_block(1, 0, 100, 10, 10)

    graph = build_support_graph(
        [block],
        [],
        ground_y=110,
    )

    result = simulate_destruction(graph, 1, 1, 10, 110, 200)

    assert not result.destroyed_blocks
    assert not result.eliminated_pigs
    assert not result.fallen_blocks
    assert result.reward == 0
    assert result.rounds == 0


def test_direct_block_destruction():
    block = make_block(1, 0, 100, 10, 10)

    graph = build_support_graph(
        [block],
        [],
        ground_y=110,
    )

    result = simulate_destruction(graph, 1, 1, 1000, 110, 200)

    assert result.destroyed_blocks == frozenset({1})
    assert result.reward == 500


def test_support_removal_causes_collapse():
    pillar = make_block(1, 0, 100, 20, 100)
    platform = make_block(2, 0, 80, 20, 20)
    pig = make_pig(3, 0, 60)

    graph = build_support_graph(
        [pillar, platform],
        [pig],
        ground_y=200,
    )

    result = simulate_destruction(graph, 1, 10, 2000, 200, 200)

    assert result.destroyed_blocks == frozenset({1})
    assert result.fallen_blocks == frozenset({2})
    assert result.fallen_pigs == frozenset({3})
    assert not result.eliminated_pigs
    assert result.rounds == 1


def test_destruction_secondary_pig_impact():
    pillar = make_block(1, 0, 100, 60, 200)
    platform = make_block(2, 0, 80, 100, 20)
    pig = make_pig(3, 70, 280)

    graph = build_support_graph(
        [pillar, platform],
        [pig],
        ground_y=300,
    )

    result = simulate_destruction(graph, 1, 10, 2000, 300, 200)

    assert 1 in result.destroyed_blocks
    assert 2 in result.fallen_blocks
    assert 3 in result.eliminated_pigs
    assert result.secondary_impacts


def test_destruction_deterministic():
    pillar = make_block(1, 0, 100, 20, 100)
    platform = make_block(2, 0, 80, 20, 20)

    graph = build_support_graph(
        [pillar, platform],
        [],
        ground_y=200,
    )

    first = simulate_destruction(graph, 1, 10, 2000, 200, 200)

    second = simulate_destruction(graph, 1, 10, 2000, 200, 200)

    assert first == second
