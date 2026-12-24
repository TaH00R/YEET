import pytest

from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_planner import (
    candidate_projectile,
    rank_ability_launches,
)
from yeet.planning.ability_search import AbilitySearchConfig
from yeet.planning.candidate import ShotCandidate
from yeet.planning.ranking import RankingResult, rank_shots
from yeet.world.abilities import BirdAbility
from yeet.world.entities import EntityObservation, Pig
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)

LAUNCH = LaunchModel(
    LaunchModelKind.LINEAR,
    2.0,
    2.0,
)

POSITION = LaunchPositionModel(
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0),
    100.0,
)

COORDINATES = SlingshotCoordinates(
    Point(0, 100),
    1.0,
)


def make_candidate(identifier, distance=50.0, angle=0.0):
    return ShotCandidate(
        candidate_id=identifier,
        pullback_distance=distance,
        pullback_angle=angle,
        projectile_mass=100.0,
        impact_speed=100.0,
        flight_time=1.0,
        target_id=1,
    )


def make_graph():
    bbox = BoundingBox(90, 100, 20, 20)

    pig = Pig(
        EntityObservation(
            1,
            bbox.center,
            bbox,
            1.0,
        )
    )

    return build_support_graph(
        (),
        (pig,),
        ground_y=200.0,
    )


def plan(
    candidates,
    ability=BirdAbility.ACCELERATE,
    max_launches=8,
):
    graph = make_graph()

    ranking = rank_shots(
        graph,
        candidates,
        ground_y=200.0,
        gravity=10.0,
    )

    return rank_ability_launches(
        ranking,
        graph,
        COORDINATES,
        LAUNCH,
        POSITION,
        ability,
        gravity=10.0,
        ground_y=200.0,
        max_launches=max_launches,
        config=AbilitySearchConfig(duration=3.0),
    )


def test_projectile_reconstruction():
    candidate = make_candidate(1)

    projectile = candidate_projectile(
        candidate,
        LAUNCH,
        POSITION,
        10.0,
    )

    assert projectile.origin == Point(0, 0)
    assert projectile.velocity == Point(100, 0)
    assert projectile.gravity == 10.0


def test_projectile_angle():
    candidate = make_candidate(
        1,
        distance=50.0,
        angle=45.0,
    )

    projectile = candidate_projectile(
        candidate,
        LAUNCH,
        POSITION,
        10.0,
    )

    assert projectile.velocity.x == pytest.approx(100 / 2**0.5)
    assert projectile.velocity.y == pytest.approx(100 / 2**0.5)


def test_multiple_launches():
    result = plan(
        [
            make_candidate(1, 40),
            make_candidate(2, 50),
            make_candidate(3, 60),
        ]
    )

    assert result.evaluated_launches == 3
    assert result.best is not None
    assert result.best_ordinary is not None


def test_launch_budget():
    result = plan(
        [
            make_candidate(1, 40),
            make_candidate(2, 50),
            make_candidate(3, 60),
        ],
        max_launches=2,
    )

    assert result.available_launches == 3
    assert result.evaluated_launches == 2


def test_duplicate_launches_removed():
    result = plan(
        [
            make_candidate(1, 50),
            make_candidate(2, 50),
            make_candidate(3, 60),
        ]
    )

    assert result.evaluated_launches == 2


def test_ranked_by_score():
    result = plan(
        [
            make_candidate(1, 40),
            make_candidate(2, 50),
            make_candidate(3, 60),
        ]
    )

    scores = [launch.score for launch in result.launches]

    assert scores == sorted(scores, reverse=True)


def test_gain_not_negative():
    result = plan(
        [
            make_candidate(1, 40),
            make_candidate(2, 50),
        ]
    )

    assert result.gain >= 0


def test_prediction_accounting():
    result = plan(
        [
            make_candidate(1, 40),
            make_candidate(2, 60),
        ]
    )

    assert result.attempted_predictions >= result.evaluated_predictions

    assert result.evaluated_predictions == sum(
        launch.search.evaluated for launch in result.launches
    )


def test_inactive_ability():
    result = plan(
        [
            make_candidate(1, 40),
            make_candidate(2, 60),
        ],
        ability=BirdAbility.NONE,
    )

    assert not result.uses_ability
    assert result.gain == 0
    assert result.evaluated_predictions == 2


def test_unknown_ability():
    result = plan(
        [make_candidate(1)],
        ability=BirdAbility.UNKNOWN,
    )

    assert not result.uses_ability
    assert result.best.activation_time is None


def test_empty_ranking():
    result = rank_ability_launches(
        RankingResult(()),
        make_graph(),
        COORDINATES,
        LAUNCH,
        POSITION,
        BirdAbility.ACCELERATE,
        gravity=10.0,
        ground_y=200.0,
    )

    assert result.best is None
    assert result.best_ordinary is None
    assert result.gain == 0
    assert result.evaluated_predictions == 0


def test_deterministic_ranking():
    candidates = [
        make_candidate(1, 40),
        make_candidate(2, 50),
    ]

    assert plan(candidates) == plan(candidates)


@pytest.mark.parametrize("budget", [0, -1, 65, True])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        plan(
            [make_candidate(1)],
            max_launches=budget,
        )
