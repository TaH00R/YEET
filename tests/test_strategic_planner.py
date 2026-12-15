from math import hypot

import pytest

from yeet.physics.collision import CollisionBox, CollisionScene
from yeet.physics.collision_planner import (
    evaluate_collision_aware_shot,
)
from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.physics.support_graph import build_support_graph
from yeet.planning.planner import plan_level
from yeet.planning.trajectory_adapter import (
    trajectory_to_candidate,
)
from yeet.world.entities import EntityObservation, Pig
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)

GRAVITY = 200.0

LAUNCH_MODEL = LaunchModel(
    LaunchModelKind.LINEAR,
    10.0,
    10.0,
)

POSITION_MODEL = LaunchPositionModel(
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0),
    60.0,
)


def make_trajectory():
    trajectory = evaluate_collision_aware_shot(
        target=Point(400, 0),
        distance=60,
        angle=45,
        launch_model=LAUNCH_MODEL,
        position_model=POSITION_MODEL,
        gravity=GRAVITY,
        obstacles=(),
    )

    assert trajectory is not None

    return trajectory


def make_pig(identifier, x, y):
    bbox = BoundingBox(x, y, 20, 20)

    return Pig(
        EntityObservation(
            identifier,
            bbox.center,
            bbox,
            1.0,
        )
    )


def test_trajectory_adapter_miss():
    trajectory = make_trajectory()

    candidate = trajectory_to_candidate(
        1,
        trajectory,
        CollisionScene((), 0),
        1,
    )

    assert candidate.target_id is None
    assert candidate.pullback_distance == 60
    assert candidate.pullback_angle == 45
    assert candidate.flight_time == trajectory.plan.flight_time


def test_trajectory_adapter_collision():
    trajectory = make_trajectory()

    time = trajectory.plan.flight_time / 2

    position = trajectory.plan.projectile.position_at(time)

    box = CollisionBox(
        identifier="42",
        minimum=Point(
            position.x - 5,
            position.y - 5,
        ),
        maximum=Point(
            position.x + 5,
            position.y + 5,
        ),
    )

    scene = CollisionScene((box,), 0)

    collision = scene.first_collision(
        trajectory.plan.projectile,
        trajectory.plan.flight_time,
    )

    assert collision is not None

    candidate = trajectory_to_candidate(
        1,
        trajectory,
        scene,
        1,
    )

    assert candidate.target_id == 42
    assert candidate.flight_time == collision.time

    assert candidate.impact_speed == pytest.approx(
        hypot(
            collision.velocity.x,
            collision.velocity.y,
        )
    )


def test_empty_level():
    graph = build_support_graph(
        [],
        [],
        ground_y=500,
    )

    result = plan_level(
        graph=graph,
        coordinates=SlingshotCoordinates(Point(0, 490)),
        launch_model=LAUNCH_MODEL,
        position_model=POSITION_MODEL,
        gravity=GRAVITY,
        ground_y=500,
        projectile_mass=1,
    )

    assert result.best is None
    assert result.searched_targets == 0
    assert result.generated_candidates == 0
    assert not result.productive


def test_single_pig_level():
    pig = make_pig(1, 390, 480)

    graph = build_support_graph(
        [],
        [pig],
        ground_y=500,
    )

    result = plan_level(
        graph=graph,
        coordinates=SlingshotCoordinates(Point(0, 490)),
        launch_model=LAUNCH_MODEL,
        position_model=POSITION_MODEL,
        gravity=GRAVITY,
        ground_y=500,
        projectile_mass=10,
        radius=5,
    )

    assert result.searched_targets == 1
    assert result.reachable_targets == 1
    assert result.generated_candidates > 0
    assert result.best is not None
    assert result.best.candidate.target_id == 1
    assert result.best.eliminated_pigs == 1
    assert result.best.level_completed
    assert result.productive


def test_planner_deterministic():
    pig = make_pig(1, 390, 480)

    graph = build_support_graph(
        [],
        [pig],
        ground_y=500,
    )

    parameters = {
        "graph": graph,
        "coordinates": SlingshotCoordinates(Point(0, 490)),
        "launch_model": LAUNCH_MODEL,
        "position_model": POSITION_MODEL,
        "gravity": GRAVITY,
        "ground_y": 500,
        "projectile_mass": 10,
        "radius": 5,
    }

    first = plan_level(**parameters)
    second = plan_level(**parameters)

    assert first == second
