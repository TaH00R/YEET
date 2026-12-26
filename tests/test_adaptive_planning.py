from types import SimpleNamespace

import pytest

from yeet.physics.shot_planner import ShotDomain
from yeet.planning.adaptive import select_adaptive
from yeet.planning.experience import (
    ShotExperience,
    best_experiences,
    extract_experiences,
)
from yeet.planning.exploration import (
    already_attempted,
    inside_domain,
    parameter_distance,
    propose_parameters,
)


def experience(
    distance=63.6,
    angle=15.2,
    stars=2,
    score=31260,
    shots=1,
):
    return ShotExperience(
        distance,
        angle,
        stars,
        score,
        shots,
    )


def evaluation(distance, angle, utility=500):
    return SimpleNamespace(
        candidate=SimpleNamespace(
            pullback_distance=distance,
            pullback_angle=angle,
        ),
        utility=utility,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("distance", 0),
        ("distance", -10),
        ("distance", float("inf")),
        ("angle", float("nan")),
        ("stars", -1),
        ("stars", 4),
        ("stars", True),
        ("score", -100),
        ("score", True),
        ("shots", 0),
        ("shots", -1),
    ],
)
def test_invalid_experience(field, value):
    with pytest.raises(ValueError):
        experience(**{field: value})


def test_stars_take_priority():
    low = experience(stars=1, score=50000)
    high = experience(stars=2, score=30000)

    assert best_experiences((low, high), 1) == (high,)


def test_score_take_priority():
    low = experience(score=30000)
    high = experience(score=34000)

    assert best_experiences((low, high), 1) == (high,)


def test_fewer_shots_preferred():
    low = experience(shots=2)
    high = experience(shots=1)

    assert best_experiences((low, high), 1) == (high,)


def test_missing_score():
    item = experience(score=None)

    assert item.quality == (2, -1, -1)


def test_extract_completed_attempt():
    attempts = [
        {
            "result": {
                "state": "victory",
                "complete": True,
                "stars": 2,
                "score": 31260,
            },
            "shots": [
                {
                    "executed": True,
                    "shot": {
                        "distance": 63.6,
                        "angle": 15.2,
                    },
                }
            ],
        }
    ]

    assert extract_experiences(attempts) == (experience(),)


def test_extract_multi_shot_attempt():
    attempts = [
        {
            "result": {
                "state": "victory",
                "complete": True,
                "stars": 1,
                "score": 20000,
            },
            "shots": [
                {
                    "executed": True,
                    "shot": {
                        "distance": 48.0,
                        "angle": 20.0,
                    },
                },
                {
                    "executed": True,
                    "shot": {
                        "distance": 63.6,
                        "angle": 15.2,
                    },
                },
            ],
        }
    ]

    assert extract_experiences(attempts) == (
        experience(
            distance=48.0,
            angle=20.0,
            stars=1,
            score=20000,
            shots=2,
        ),
    )


def test_incomplete_attempt_ignored():
    assert extract_experiences([{"result": None, "shots": []}]) == ()


def test_extract_defeat():
    attempts = [
        {
            "result": {
                "state": "defeat",
                "complete": True,
                "stars": None,
                "score": None,
            },
            "shots": [
                {
                    "executed": True,
                    "shot": {
                        "distance": 63.6,
                        "angle": 15.2,
                    },
                }
            ],
        }
    ]

    assert extract_experiences(attempts) == (experience(stars=0, score=None),)


def test_duplicate_parameter():
    assert already_attempted(
        63.7,
        15.3,
        [(63.6, 15.2)],
    )


def test_new_parameter():
    assert not already_attempted(
        66.0,
        15.2,
        [(63.6, 15.2)],
    )


def test_parameter_distance_identity():
    assert (
        parameter_distance(
            (63.6, 15.2),
            (63.6, 15.2),
        )
        == 0
    )


def test_parameter_distance_symmetry():
    first = (60.0, 15.0)
    second = (65.0, 18.0)

    assert parameter_distance(
        first,
        second,
    ) == parameter_distance(second, first)


def test_proposals_respect_domain():
    domain = ShotDomain()

    proposals = propose_parameters(
        (experience(),),
        (),
        domain,
    )

    assert proposals

    assert all(inside_domain(distance, angle, domain) for distance, angle in proposals)


def test_proposals_unique():
    proposals = propose_parameters(
        (experience(),),
        (),
        ShotDomain(),
    )

    assert len(proposals) == len(set(proposals))


def test_proposals_exclude_history():
    excluded = (
        (63.6, 15.2),
        (74.2, 15.2),
    )

    proposals = propose_parameters(
        (experience(),),
        excluded,
        ShotDomain(),
    )

    assert all(
        not already_attempted(
            distance,
            angle,
            excluded,
        )
        for distance, angle in proposals
    )


def test_local_exploration_available():
    proposals = propose_parameters(
        (experience(),),
        ((63.6, 15.2),),
        ShotDomain(),
    )

    assert (63.6, 16.2) in proposals


def test_empty_experience_global_search():
    proposals = propose_parameters(
        (),
        (),
        ShotDomain(),
    )

    assert len(proposals) == 117


def test_select_without_experience():
    low = evaluation(60, 15, 100)
    high = evaluation(65, 15, 500)

    assert (
        select_adaptive(
            [low, high],
            (),
            (),
        )
        is high
    )


def test_select_promising_region():
    promising = evaluation(65.6, 16.2)
    distant = evaluation(80, 40)

    assert (
        select_adaptive(
            [promising, distant],
            (experience(),),
            ((63.6, 15.2),),
        )
        is promising
    )


def test_exploration_round():
    nearby = evaluation(65.6, 16.2)
    distant = evaluation(85, 40)

    experiences = (
        experience(),
        experience(distance=67.8),
        experience(distance=74.2),
    )

    excluded = tuple((item.distance, item.angle) for item in experiences)

    assert (
        select_adaptive(
            [nearby, distant],
            experiences,
            excluded,
        )
        is distant
    )


def test_exhausted_strategy_pool():
    candidate = evaluation(63.6, 15.2)

    assert (
        select_adaptive(
            [candidate],
            (experience(),),
            ((63.6, 15.2),),
        )
        is None
    )


def test_defeat_does_not_attract_weak_nearby_shots():
    failed = experience(distance=49.2, angle=63.4, stars=0, score=None, shots=3)
    nearby = evaluation(49.6, 65.6, utility=160)
    strong = evaluation(53.2, 31.4, utility=4938)

    assert select_adaptive([nearby, strong], (failed,), ((49.2, 63.4),)) is strong


def test_three_defeats_still_prefer_strong_shots():
    failed = tuple(
        experience(distance=49 + index, angle=63, stars=0, score=None, shots=3)
        for index in range(3)
    )
    strong = evaluation(53.2, 61.0, utility=4938)
    distant = evaluation(90, 15, utility=160)

    excluded = tuple((item.distance, item.angle) for item in failed)

    assert select_adaptive([distant, strong], failed, excluded) is strong


def test_repeated_low_star_wins_move_the_search_elsewhere():
    won = (
        experience(distance=64.8, angle=23.9, stars=1),
        experience(distance=64.8, angle=23.4, stars=2),
    )
    excluded = tuple((item.distance, item.angle) for item in won)
    nearby = evaluation(63.8, 23.4, utility=1800)
    saturated = evaluation(84.0, 23.4, utility=1800)
    different = evaluation(63.0, 45.0, utility=1200)

    assert (
        select_adaptive([nearby, saturated, different], won, excluded, 61.0)
        is different
    )
    assert select_adaptive([nearby], won, excluded, 61.0) is nearby


def test_single_low_star_win_still_refines_nearby():
    won = (experience(distance=60.0, angle=23.9, stars=1),)
    nearby = evaluation(60.0, 25.0, utility=1200)
    different = evaluation(60.0, 45.0, utility=1200)

    assert select_adaptive([nearby, different], won, ((60.0, 23.9),)) is nearby
