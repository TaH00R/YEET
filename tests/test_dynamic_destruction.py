from types import SimpleNamespace

import pytest

from yeet.physics.dynamic_damage import (
    DynamicDamageConfig,
    evaluate_dynamic_damage,
    significant_collision,
    strongest_collisions,
)
from yeet.physics.dynamic_destruction import (
    DynamicDestruction,
)
from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.simulation import SimulationWorld
from yeet.physics.simulation_config import SimulationConfig
from yeet.physics.simulation_state import CollisionEvent
from yeet.physics.vector import Vec2
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
    PigVariant,
)
from yeet.world.geometry import BoundingBox

ZERO = Vec2()


def collision(
    speed=500,
    impulse=500,
    first=1,
    second=2,
):
    return CollisionEvent(
        first_id=first,
        second_id=second,
        time=0.1,
        point=ZERO,
        normal=Vec2(1, 0),
        approach_speed=speed,
        normal_impulse=impulse,
        friction_impulse=0,
        dissipated_energy=0,
    )


def observation(identifier):
    bbox = BoundingBox(
        identifier * 20,
        0,
        10,
        10,
    )

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        1.0,
    )


def pig(identifier=2):
    return Pig(
        observation=observation(identifier),
        variant=PigVariant.MEDIUM,
    )


def block(identifier=2, material=Material.WOOD):
    return Block(
        observation=observation(identifier),
        material=material,
        shape=ObjectShape.RECTANGLE,
    )


def body(
    identifier,
    position=ZERO,
    velocity=ZERO,
    mass=1,
    static=False,
):
    return RigidBody(
        identifier=identifier,
        shape=BodyShape.CIRCLE,
        position=position,
        velocity=velocity,
        mass=mass,
        width=10,
        height=10,
        static=static,
        restitution=0,
        friction=0,
    )


def make_world():
    return SimulationWorld(
        (
            body(1, mass=10),
            body(2, position=Vec2(10, 0)),
        ),
        SimulationConfig(gravity=0),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_impact_speed": -1},
        {"minimum_impact_speed": float("nan")},
        {"minimum_impulse": -1},
        {"minimum_impulse": float("inf")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        DynamicDamageConfig(**kwargs)


@pytest.mark.parametrize(
    "speed,impulse,expected",
    [
        (500, 500, True),
        (39, 500, False),
        (500, 9, False),
        (40, 10, True),
        (0, 500, False),
    ],
)
def test_collision_filter(speed, impulse, expected):
    assert (
        significant_collision(
            collision(speed, impulse),
            DynamicDamageConfig(),
        )
        is expected
    )


def test_resting_contact_ignored():
    events = tuple(collision(speed=2, impulse=100) for _ in range(240))

    assert (
        strongest_collisions(
            events,
            DynamicDamageConfig(),
        )
        == ()
    )


def test_duplicate_solver_impulses():
    weak = collision(speed=100)
    strong = collision(speed=500)

    result = strongest_collisions(
        (weak, strong, strong),
        DynamicDamageConfig(),
    )

    assert result == (strong,)


def test_reversed_pair_deduplication():
    first = collision(
        speed=100,
        first=1,
        second=2,
    )

    second = collision(
        speed=500,
        first=2,
        second=1,
    )

    assert strongest_collisions(
        (first, second),
        DynamicDamageConfig(),
    ) == (second,)


def test_multiple_pairs_preserved():
    first = collision(first=1, second=2)
    second = collision(first=2, second=3)

    assert strongest_collisions(
        (first, second),
        DynamicDamageConfig(),
    ) == (first, second)


def test_strong_pig_impact():
    result = evaluate_dynamic_damage(
        pig(),
        1,
        1,
        collision(),
    )

    assert result.eliminated
    assert result.removed
    assert not result.destroyed


def test_terrain_cannot_be_destroyed():
    result = evaluate_dynamic_damage(
        block(material=Material.TERRAIN),
        1,
        100,
        collision(speed=1000),
    )

    assert result is None


@pytest.mark.parametrize("mass", [0, -1, float("nan")])
def test_invalid_source_mass(mass):
    with pytest.raises(ValueError):
        evaluate_dynamic_damage(
            pig(),
            1,
            mass,
            collision(),
        )


def test_missing_entity_body():
    with pytest.raises(ValueError):
        DynamicDestruction(
            make_world(),
            {99: pig(99)},
        )


def test_entity_identifier_mismatch():
    with pytest.raises(ValueError):
        DynamicDestruction(
            make_world(),
            {1: pig(2)},
        )


def test_eliminated_body_removed():
    world = make_world()

    destruction = DynamicDestruction(
        world,
        {2: pig()},
    )

    destruction.process_step(
        world,
        SimpleNamespace(events=(collision(),)),
    )

    assert destruction.eliminated_pigs == {2}
    assert len(world.bodies) == 1


def test_duplicate_damage_not_counted():
    world = make_world()

    destruction = DynamicDestruction(
        world,
        {2: pig()},
    )

    step = SimpleNamespace(events=(collision(), collision()))

    destruction.process_step(world, step)
    destruction.process_step(world, step)

    assert destruction.eliminated_pigs == {2}
    assert len(destruction.damage_events) == 1


def test_non_destructive_contact_preserves_body():
    world = make_world()

    destruction = DynamicDestruction(
        world,
        {2: pig()},
    )

    destruction.process_step(
        world,
        SimpleNamespace(events=(collision(speed=2, impulse=100),)),
    )

    assert len(world.bodies) == 2
    assert not destruction.eliminated_pigs


def test_static_target_preserved():
    world = SimulationWorld(
        (
            body(1, mass=10),
            body(
                2,
                position=Vec2(10, 0),
                static=True,
            ),
        )
    )

    destruction = DynamicDestruction(
        world,
        {2: block()},
    )

    destruction.process_step(
        world,
        SimpleNamespace(events=(collision(),)),
    )

    assert len(world.bodies) == 2
    assert not destruction.destroyed_blocks


def test_direct_dynamic_pig_elimination():
    world = SimulationWorld(
        (
            body(
                1,
                position=Vec2(-30, 0),
                velocity=Vec2(500, 0),
                mass=10,
            ),
            body(2),
        ),
        SimulationConfig(gravity=0),
    )

    result = DynamicDestruction(
        world,
        {2: pig()},
    ).simulate(0.2)

    assert result.eliminated_pigs == frozenset({2})
    assert result.reward == 5000
    assert result.removed_ids == frozenset({2})


def test_empty_simulation():
    result = DynamicDestruction(
        SimulationWorld(),
        {},
    ).simulate(0.1)

    assert result.reward == 0
    assert result.damage_events == ()
    assert result.removed_ids == frozenset()


def test_simulation_preserves_input_world():
    original = make_world()

    clone = original.clone()

    DynamicDestruction(
        clone,
        {2: pig()},
    ).process_step(
        clone,
        SimpleNamespace(events=(collision(),)),
    )

    assert len(original.bodies) == 2
    assert len(clone.bodies) == 1
