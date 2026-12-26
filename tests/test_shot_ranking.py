from dataclasses import replace

import pytest

from yeet.physics.support_graph import build_support_graph
from yeet.planning.candidate import ShotCandidate
from yeet.planning.evaluation import (
    EvaluationConfig,
    evaluate_shot,
)
from yeet.planning.ranking import rank_shots
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
)
from yeet.world.geometry import BoundingBox

GRAVITY = 233.456866
GROUND_Y = 300


def observation(identifier, x, y, width, height):
    bbox = BoundingBox(x, y, width, height)

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        1.0,
    )


@pytest.fixture
def graph():
    blocks = [
        Block(
            observation(1, 0, 100, 60, 200),
            Material.WOOD,
            ObjectShape.RECTANGLE,
        ),
        Block(
            observation(2, 0, 80, 100, 20),
            Material.STONE,
            ObjectShape.RECTANGLE,
        ),
    ]

    pigs = [
        Pig(observation(3, 70, 280, 20, 20)),
        Pig(observation(4, 200, 280, 20, 20)),
    ]

    return build_support_graph(
        blocks,
        pigs,
        ground_y=GROUND_Y,
    )


def candidate(
    identifier=1,
    target=1,
    speed=2000,
    mass=10,
    flight_time=1,
):
    return ShotCandidate(
        candidate_id=identifier,
        pullback_distance=60,
        pullback_angle=45,
        projectile_mass=mass,
        impact_speed=speed,
        flight_time=flight_time,
        target_id=target,
    )


def test_candidate_energy():
    shot = candidate(speed=100, mass=2)

    assert shot.kinetic_energy == 10000
    assert shot.momentum == 200


def test_invalid_candidate():
    with pytest.raises(ValueError):
        candidate(mass=-1)


def test_missed_shot(graph):
    result = evaluate_shot(
        graph,
        candidate(target=None),
        GROUND_Y,
        GRAVITY,
    )

    assert result.reward == 0
    assert result.utility == -25
    assert result.remaining_pigs == 2
    assert result.destruction is None


def test_direct_elimination(graph):
    result = evaluate_shot(
        graph,
        candidate(target=4),
        GROUND_Y,
        GRAVITY,
    )

    assert result.eliminated_pigs == 1
    assert result.remaining_pigs == 1
    assert result.reward == 5000
    assert not result.level_completed


def test_indirect_elimination(graph):
    result = evaluate_shot(
        graph,
        candidate(target=1),
        GROUND_Y,
        GRAVITY,
    )

    assert result.eliminated_pigs == 1
    assert result.destroyed_blocks == 1
    assert result.fallen_blocks == 1
    assert result.reward == 5600


def test_structural_shot_preferred(graph):
    result = rank_shots(
        graph,
        [
            candidate(identifier=1, target=4),
            candidate(identifier=2, target=1),
            candidate(identifier=3, target=None),
        ],
        GROUND_Y,
        GRAVITY,
    )

    assert result.best is not None
    assert result.best.candidate.candidate_id == 2
    assert result.evaluated_count == 3
    assert result.productive_count == 2


def test_faster_shot_preferred(graph):
    result = rank_shots(
        graph,
        [
            candidate(
                identifier=1,
                target=4,
                flight_time=3,
            ),
            candidate(
                identifier=2,
                target=4,
                flight_time=1,
            ),
        ],
        GROUND_Y,
        GRAVITY,
    )

    assert result.best.candidate.candidate_id == 2


def test_deterministic_tie_breaking(graph):
    first = candidate(identifier=1, target=4)
    second = replace(first, candidate_id=2)

    result = rank_shots(
        graph,
        [second, first],
        GROUND_Y,
        GRAVITY,
    )

    assert result.best.candidate.candidate_id == 1


def test_empty_candidates(graph):
    result = rank_shots(
        graph,
        [],
        GROUND_Y,
        GRAVITY,
    )

    assert result.best is None
    assert result.evaluated_count == 0


def test_duplicate_candidate_ids(graph):
    shot = candidate()

    with pytest.raises(ValueError):
        rank_shots(
            graph,
            [shot, shot],
            GROUND_Y,
            GRAVITY,
        )


def test_completion_bonus():
    pig = Pig(observation(1, 0, 280, 20, 20))

    graph = build_support_graph(
        [],
        [pig],
        ground_y=GROUND_Y,
    )

    result = evaluate_shot(
        graph,
        candidate(target=1),
        GROUND_Y,
        GRAVITY,
    )

    assert result.level_completed
    assert result.remaining_pigs == 0
    assert result.elimination_fraction == 1
    assert result.reward == 5000
    assert result.utility == 14975


def test_configurable_evaluation(graph):
    result = evaluate_shot(
        graph,
        candidate(target=4),
        GROUND_Y,
        GRAVITY,
        EvaluationConfig(
            pig_reward=1000,
            flight_time_penalty=0,
        ),
    )

    assert result.utility == 1000


def test_equal_block_shots_prefer_the_one_guarding_a_pig():
    blocks = [
        Block(observation(1, 0, 280, 20, 20), Material.WOOD, ObjectShape.RECTANGLE),
        Block(observation(2, 180, 280, 20, 20), Material.WOOD, ObjectShape.RECTANGLE),
    ]
    graph = build_support_graph(
        blocks,
        [Pig(observation(3, 205, 280, 20, 20))],
        ground_y=GROUND_Y,
    )

    remote, guarding = (
        evaluate_shot(graph, candidate(identifier, identifier), GROUND_Y, GRAVITY)
        for identifier in (1, 2)
    )

    assert remote.reward == guarding.reward == 500
    assert guarding.utility > remote.utility
    assert guarding.utility < 1000
