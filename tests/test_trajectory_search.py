from math import cos, radians, sin

import pytest

from yeet.physics.collision import CollisionBox
from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotDomain,
    evaluate_shot,
)
from yeet.physics.trajectory_search import (
    SearchConfig,
    search_trajectories,
)
from yeet.world.geometry import Point


@pytest.fixture
def launch_model():
    return LaunchModel(
        LaunchModelKind.LINEAR,
        10,
        10,
    )


@pytest.fixture
def position_model():
    return LaunchPositionModel(
        (0, 0, 0),
        (0, 0, 0),
        60,
    )


@pytest.fixture
def target():
    return Point(400, 0)


def test_multiple_candidates(
    launch_model,
    position_model,
    target,
):
    result = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
    )

    assert result.best is not None
    assert result.reachable
    assert len(result.candidates) > 1
    assert result.best.plan.miss_distance < 1
    assert result.blocked == 0
    assert result.evaluated >= result.valid


def test_candidates_sorted(
    launch_model,
    position_model,
    target,
):
    result = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
    )

    errors = [candidate.plan.miss_distance for candidate in result.candidates]

    assert errors == sorted(errors)


def test_candidate_diversity(
    launch_model,
    position_model,
    target,
):
    config = SearchConfig(
        minimum_separation=3,
    )

    result = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
        config=config,
    )

    for index, candidate in enumerate(result.candidates):
        for other in result.candidates[index + 1 :]:
            distance = abs(candidate.plan.distance - other.plan.distance)

            angle = abs(candidate.plan.angle - other.plan.angle)

            assert distance >= 3 or angle >= 3


def test_avoids_obstacle(
    launch_model,
    position_model,
    target,
):
    obstacle = CollisionBox(
        "wall",
        Point(180, -100),
        Point(220, 40),
    )

    direct = evaluate_shot(
        target,
        40,
        15,
        launch_model,
        position_model,
        200,
    )

    assert direct is not None

    result = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
        obstacles=[obstacle],
    )

    assert result.blocked > 0
    assert result.best is not None
    assert result.reachable
    assert not result.best.blocked
    assert all(not candidate.blocked for candidate in result.candidates)


def test_impenetrable_wall(
    launch_model,
    position_model,
    target,
):
    obstacle = CollisionBox(
        "wall",
        Point(100, -10000),
        Point(110, 10000),
    )

    result = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
        obstacles=[obstacle],
    )

    assert result.best is None
    assert not result.reachable
    assert result.valid > 0
    assert result.blocked == result.valid
    assert result.candidates == ()


def test_unreachable_target(
    launch_model,
    position_model,
):
    result = search_trajectories(
        Point(100000, 0),
        launch_model,
        position_model,
        200,
    )

    assert not result.reachable
    assert result.hits == ()


def test_target_behind_slingshot(
    launch_model,
    position_model,
):
    result = search_trajectories(
        Point(-400, 0),
        launch_model,
        position_model,
        200,
    )

    assert result.best is None
    assert result.valid == 0


def test_respects_domain(
    launch_model,
    position_model,
):
    domain = ShotDomain(
        30,
        50,
        15,
        45,
    )

    result = search_trajectories(
        Point(300, 0),
        launch_model,
        position_model,
        200,
        domain=domain,
    )

    assert result.best is not None

    for candidate in result.candidates:
        assert 30 <= candidate.plan.distance <= 50
        assert 15 <= candidate.plan.angle <= 45


def test_fixed_domain(
    launch_model,
    position_model,
):
    distance = 40
    angle = 45

    velocity = launch_model.predict(
        Point(
            distance * cos(radians(angle)),
            distance * sin(radians(angle)),
        )
    )

    target = Point(
        velocity.x,
        velocity.y - 100,
    )

    result = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
        domain=ShotDomain(
            distance,
            distance,
            angle,
            angle,
        ),
    )

    assert result.evaluated == 1
    assert result.reachable
    assert len(result.candidates) == 1
    assert result.best.plan.miss_distance < 1e-8


def test_deterministic_search(
    launch_model,
    position_model,
    target,
):
    first = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
    )

    second = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
    )

    assert first == second


def test_result_limit(
    launch_model,
    position_model,
    target,
):
    result = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
        config=SearchConfig(
            max_results=2,
        ),
    )

    assert len(result.candidates) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"coarse_step": 0},
        {"coarse_step": float("nan")},
        {"refinement_steps": (0,)},
        {"refinement_steps": (0.1, 0.5)},
        {"refinement_radius": 0},
        {"beam_width": 0},
        {"max_results": 0},
        {"max_results": 9},
        {"minimum_separation": -1},
        {"hit_tolerance": -1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SearchConfig(**kwargs)


@pytest.mark.parametrize(
    "gravity",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_gravity(
    launch_model,
    position_model,
    target,
    gravity,
):
    with pytest.raises(ValueError):
        search_trajectories(
            target,
            launch_model,
            position_model,
            gravity,
        )


def test_narrow_opening_between_coarse_samples(
    launch_model,
    position_model,
    target,
):
    config = SearchConfig(coarse_step=4.0, refinement_steps=(1.0, 0.2))
    direct = min(
        (
            evaluate_shot(
                target,
                distance,
                30 + offset / 5,
                launch_model,
                position_model,
                200,
            )
            for distance in (31, 31.4, 31.8, 32.2, 32.6)
            for offset in range(-10, 11)
        ),
        key=lambda shot: shot.miss_distance,
    )
    time = (200 - direct.projectile.origin.x) / direct.projectile.velocity.x
    height = direct.projectile.position_at(time).y
    walls = [
        CollisionBox("lower", Point(195, -10000), Point(205, height - 3)),
        CollisionBox("upper", Point(195, height + 3), Point(205, 10000)),
    ]

    result = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
        obstacles=walls,
        config=config,
    )

    assert result.reachable
    assert not result.best.blocked


def test_clear_alternative_replaces_risky_result(
    launch_model,
    position_model,
    target,
):
    def search(**options):
        return search_trajectories(
            target,
            launch_model,
            position_model,
            200,
            **options,
        )

    risky = search().best.plan

    def is_clear(shot):
        return shot.plan.angle > risky.angle + 1

    result = search(is_clear=is_clear, clear_tolerance=20)

    assert is_clear(result.best)
    assert result.best.plan.miss_distance <= 20


def test_risky_result_is_kept_without_an_alternative(
    launch_model,
    position_model,
    target,
):
    result = search_trajectories(
        target,
        launch_model,
        position_model,
        200,
        is_clear=lambda shot: False,
        clear_tolerance=20,
    )

    assert result.reachable


def test_neighborhood_sweep_finds_an_unsampled_clear_shot(
    launch_model,
    position_model,
    target,
):
    config = SearchConfig(coarse_step=4.0, refinement_steps=(1.0, 0.2))

    def search(**options):
        return search_trajectories(
            target,
            launch_model,
            position_model,
            200,
            config=config,
            **options,
        )

    risky = search().best.plan
    wanted = (round(risky.distance + 1.8, 1), round(risky.angle + 2.2, 1))

    result = search(
        is_clear=lambda shot: (
            (round(shot.plan.distance, 1), round(shot.plan.angle, 1)) == wanted
        ),
        clear_tolerance=200,
    )

    assert (
        round(result.best.plan.distance, 1),
        round(result.best.plan.angle, 1),
    ) == wanted
