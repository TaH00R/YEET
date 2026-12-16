from math import pi

import pytest

from yeet.physics.contact import resolve_contact
from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.rigid_collision import circle_contact
from yeet.physics.rigid_geometry import to_world
from yeet.physics.simulation import SimulationWorld
from yeet.physics.simulation_config import SimulationConfig
from yeet.physics.terrain import (
    TerrainSegment,
    flat_ground,
    terrain_from_points,
)
from yeet.physics.vector import Vec2

ZERO = Vec2()


def circle(
    identifier=1,
    position=ZERO,
    velocity=ZERO,
    radius=5.0,
    mass=1.0,
    restitution=0.0,
    friction=0.5,
):
    return RigidBody(
        identifier=identifier,
        shape=BodyShape.CIRCLE,
        position=position,
        velocity=velocity,
        mass=mass,
        width=radius * 2,
        height=radius * 2,
        restitution=restitution,
        friction=friction,
    )


def rectangle(
    identifier=1,
    position=ZERO,
    width=20,
    height=10,
    mass=2,
    angle=0,
):
    return RigidBody(
        identifier=identifier,
        shape=BodyShape.RECTANGLE,
        position=position,
        width=width,
        height=height,
        mass=mass,
        angle=angle,
        restitution=0,
        friction=0.8,
    )


def config(**kwargs):
    return SimulationConfig(**kwargs)


def test_horizontal_terrain():
    segment = TerrainSegment(Vec2(-100, 0), Vec2(100, 0))

    assert segment.length == 200
    assert segment.angle == 0
    assert segment.normal == Vec2(0, 1)


def test_sloped_terrain():
    segment = TerrainSegment(Vec2(0, 0), Vec2(100, 100))

    assert segment.angle == pytest.approx(pi / 4)
    assert segment.normal.length == pytest.approx(1)


@pytest.mark.parametrize(
    "start,end",
    [
        (Vec2(10, 0), Vec2(0, 0)),
        (Vec2(0, 0), Vec2(0, 100)),
        (Vec2(0, 0), Vec2(0, 0)),
    ],
)
def test_invalid_terrain(start, end):
    with pytest.raises(ValueError):
        TerrainSegment(start, end)


def test_terrain_body_top_edge():
    segment = TerrainSegment(Vec2(0, 100), Vec2(100, 0))
    body = segment.to_body(-1)

    first = to_world(
        body,
        Vec2(-body.width / 2, body.height / 2),
    )

    second = to_world(
        body,
        Vec2(body.width / 2, body.height / 2),
    )

    assert first.x == pytest.approx(segment.start.x)
    assert first.y == pytest.approx(segment.start.y)
    assert second.x == pytest.approx(segment.end.x)
    assert second.y == pytest.approx(segment.end.y)


def test_terrain_polyline():
    bodies = terrain_from_points(
        (
            Vec2(0, 0),
            Vec2(50, 50),
            Vec2(100, 50),
            Vec2(150, 0),
        )
    )

    assert len(bodies) == 3
    assert all(body.static for body in bodies)
    assert {body.identifier for body in bodies} == {-1, -2, -3}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gravity": -1},
        {"timestep": 0},
        {"max_substeps": 0},
        {"velocity_iterations": 0},
        {"position_iterations": 0},
        {"travel_fraction": 0},
        {"travel_fraction": 2},
        {"penetration_slop": -1},
        {"correction_percentage": 2},
        {"restitution_threshold": -1},
        {"event_impulse_threshold": -1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        SimulationConfig(**kwargs)


def test_duplicate_identifiers():
    with pytest.raises(ValueError):
        SimulationWorld((circle(), circle()))


def test_body_copy():
    body = circle(velocity=Vec2(100, 0))
    world = SimulationWorld((body,), config(gravity=0))

    world.simulate(1)

    assert body.position == ZERO
    assert world.body(1).position.x == pytest.approx(100)


def test_world_clone():
    first = SimulationWorld(
        (circle(velocity=Vec2(100, 0)),),
        config(gravity=0),
    )

    second = first.clone()
    second.simulate(1)

    assert first.time == 0
    assert first.body(1).position == ZERO
    assert second.body(1).position.x == pytest.approx(100)


def test_remove_body():
    world = SimulationWorld((circle(),))

    removed = world.remove_body(1)

    assert removed.identifier == 1
    assert world.bodies == ()


def test_empty_world():
    world = SimulationWorld()
    result = world.simulate(0.1)

    assert world.time == pytest.approx(0.1)
    assert result.manifolds == 0
    assert result.events == ()


def test_zero_duration():
    world = SimulationWorld((circle(),))
    result = world.simulate(0)

    assert result.steps == 0
    assert result.initial == result.final


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf")],
)
def test_invalid_duration(duration):
    with pytest.raises(ValueError):
        SimulationWorld().simulate(duration)


def test_fractional_final_step():
    world = SimulationWorld((), config(timestep=0.01))
    result = world.simulate(0.025)

    assert result.steps == 3
    assert world.time == pytest.approx(0.025)


def test_free_fall():
    world = SimulationWorld(
        (circle(position=Vec2(0, 100)),),
        config(gravity=10),
    )

    world.simulate(2)

    assert world.body(1).position.y == pytest.approx(80)
    assert world.body(1).velocity.y == pytest.approx(-20)


def test_projectile_motion():
    world = SimulationWorld(
        (circle(velocity=Vec2(40, 50)),),
        config(gravity=10),
    )

    world.simulate(2)

    body = world.body(1)

    assert body.position.x == pytest.approx(80)
    assert body.position.y == pytest.approx(80)
    assert body.velocity.y == pytest.approx(30)


def test_free_fall_energy():
    world = SimulationWorld(
        (circle(position=Vec2(0, 100)),),
        config(gravity=10),
    )

    result = world.simulate(2)

    assert result.final.total_energy == pytest.approx(result.initial.total_energy)


def test_static_ground_unchanged():
    ground = flat_ground(-200, 200)
    world = SimulationWorld((ground,))

    world.simulate(0.2)

    assert world.body(-1).position == ground.position


@pytest.mark.parametrize("height", [5, 20, 50])
def test_circle_lands(height):
    world = SimulationWorld(
        (
            circle(position=Vec2(0, height)),
            flat_ground(-100, 100),
        )
    )

    world.simulate(2)

    body = world.body(1)

    assert body.position.y == pytest.approx(5, abs=0.2)
    assert abs(body.velocity.y) < 0.2


def test_resting_rectangle():
    world = SimulationWorld(
        (
            rectangle(position=Vec2(0, 5)),
            flat_ground(-100, 100),
        )
    )

    world.simulate(1)

    body = world.body(1)

    assert body.position.y == pytest.approx(5, abs=0.4)
    assert abs(body.angle) < 0.05


def test_adaptive_substeps():
    world = SimulationWorld(
        (circle(velocity=Vec2(600, 0), radius=2),),
        config(gravity=0),
    )

    assert world.substep_count(1 / 120) == (5, False)


def test_adaptive_substep_limit():
    world = SimulationWorld(
        (circle(velocity=Vec2(100000, 0), radius=2),),
        config(gravity=0, max_substeps=8),
    )

    assert world.substep_count(1 / 120) == (8, True)


def test_substeps_disabled():
    world = SimulationWorld(
        (circle(velocity=Vec2(600, 0)),),
        config(adaptive_substeps=False),
    )

    assert world.substep_count(0.01) == (1, False)


def test_elastic_collision():
    world = SimulationWorld(
        (
            circle(
                velocity=Vec2(100, 0),
                restitution=1,
                friction=0,
            ),
            circle(
                identifier=2,
                position=Vec2(30, 0),
                restitution=1,
                friction=0,
            ),
        ),
        config(gravity=0),
    )

    world.simulate(0.5)

    assert world.body(1).velocity.x == pytest.approx(0)
    assert world.body(2).velocity.x == pytest.approx(100)


def test_collision_event_recording():
    world = SimulationWorld(
        (
            circle(velocity=Vec2(100, 0)),
            circle(identifier=2, position=Vec2(20, 0)),
        ),
        config(gravity=0, event_impulse_threshold=1),
    )

    result = world.simulate(0.5)

    assert result.events

    event = result.events[0]

    assert {event.first_id, event.second_id} == {1, 2}
    assert event.approach_speed > 0
    assert event.normal_impulse > 0


def test_deterministic_simulation():
    bodies = (
        circle(position=Vec2(0, 20), velocity=Vec2(20, 0)),
        circle(identifier=2, position=Vec2(30, 5)),
        flat_ground(-100, 100),
    )

    first = SimulationWorld(bodies)
    second = SimulationWorld(reversed(bodies))

    first.simulate(0.5)
    second.simulate(0.5)

    assert first.snapshot() == second.snapshot()


def test_snapshot_is_independent():
    world = SimulationWorld(
        (circle(velocity=Vec2(100, 0)),),
        config(gravity=0),
    )

    before = world.snapshot()
    world.simulate(0.1)

    assert before.body(1).position == ZERO


def test_simulation_callback():
    world = SimulationWorld((), config(timestep=0.01))
    times = []

    world.simulate(
        0.05,
        on_step=lambda world, result: times.append(result.time),
    )

    assert len(times) == 5
    assert times[-1] == pytest.approx(0.05)


@pytest.mark.parametrize(
    "speed,expected_first,expected_second",
    [
        (5, 2.5, 2.5),
        (100, 0, 100),
    ],
)
def test_restitution_threshold(
    speed,
    expected_first,
    expected_second,
):
    first = circle(
        velocity=Vec2(speed, 0),
        restitution=1,
        friction=0,
    )

    second = circle(
        identifier=2,
        position=Vec2(10, 0),
        restitution=1,
        friction=0,
    )

    resolve_contact(
        circle_contact(first, second),
        restitution_threshold=15,
    )

    assert first.velocity.x == pytest.approx(expected_first)
    assert second.velocity.x == pytest.approx(expected_second)


def test_circle_moves_down_slope():
    slope = TerrainSegment(Vec2(0, 50), Vec2(200, 0))

    center = slope.start + (slope.end - slope.start) * 0.25 + slope.normal * 5

    world = SimulationWorld(
        (
            circle(position=center),
            slope.to_body(-1),
        )
    )

    world.simulate(1)

    body = world.body(1)

    assert body.position.x > center.x + 5
    assert body.position.y < center.y
    assert body.angular_velocity < 0


def test_collision_chain():
    bodies = tuple(
        circle(
            identifier=index + 1,
            position=Vec2(index * 10, 0),
            velocity=Vec2(100, 0) if index == 0 else ZERO,
            restitution=1,
            friction=0,
        )
        for index in range(4)
    )

    world = SimulationWorld(bodies, config(gravity=0))

    world.simulate(0.3)

    assert world.body(4).velocity.x > 90


@pytest.mark.parametrize("speed", [500, 1000, 1500])
def test_fast_projectile_hits_thin_wall(speed):
    wall = rectangle(
        identifier=2,
        position=Vec2(0, 20),
        width=3,
        height=100,
    )

    wall.static = True

    world = SimulationWorld(
        (
            circle(
                position=Vec2(-100, 20),
                velocity=Vec2(speed, 0),
                radius=3,
                mass=10,
            ),
            wall,
        ),
        config(gravity=0),
    )

    result = world.simulate(0.4)

    assert world.body(1).position.x < 0
    assert result.events
    assert not result.substep_limit_reached
