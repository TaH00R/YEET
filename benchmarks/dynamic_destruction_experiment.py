import json
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

from yeet.physics.dynamic_destruction import (
    DynamicDestruction,
)
from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.simulation import SimulationWorld
from yeet.physics.simulation_config import SimulationConfig
from yeet.physics.terrain import (
    TerrainSegment,
    flat_ground,
)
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


def observation(identifier, x, y, width, height):
    bbox = BoundingBox(x, y, width, height)

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        1.0,
    )


def pig(identifier, x=0, y=0):
    return Pig(
        observation=observation(
            identifier,
            x,
            y,
            10,
            10,
        ),
        variant=PigVariant.MEDIUM,
    )


def block(
    identifier,
    material=Material.WOOD,
    width=10,
    height=10,
):
    return Block(
        observation=observation(
            identifier,
            0,
            0,
            width,
            height,
        ),
        material=material,
        shape=ObjectShape.RECTANGLE,
    )


def circle(
    identifier,
    position,
    velocity=ZERO,
    mass=1,
    radius=5,
    restitution=0,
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
        friction=0.5,
    )


def rectangle(
    identifier,
    position,
    width=10,
    height=10,
    mass=1,
):
    return RigidBody(
        identifier=identifier,
        shape=BodyShape.RECTANGLE,
        position=position,
        mass=mass,
        width=width,
        height=height,
        friction=0.5,
        restitution=0.1,
    )


def direct_pig():
    bodies = (
        circle(
            1,
            Vec2(-40, 0),
            velocity=Vec2(500, 0),
            mass=10,
        ),
        circle(2, ZERO),
    )

    return bodies, {2: pig(2)}, 0.0, 0.5


def material_impact(material):
    bodies = (
        circle(
            1,
            Vec2(-40, 0),
            velocity=Vec2(500, 0),
            mass=10,
        ),
        rectangle(2, ZERO, mass=3),
    )

    return bodies, {2: block(2, material)}, 0.0, 0.5


def resting_pig():
    bodies = (
        circle(2, Vec2(0, 5)),
        flat_ground(-100, 100),
    )

    return bodies, {2: pig(2)}, 233.456866, 2.0


def rolling_impact():
    slope = TerrainSegment(
        Vec2(0, 100),
        Vec2(200, 0),
    )

    center = slope.start + (slope.end - slope.start) * 0.2 + slope.normal * 10

    bodies = (
        circle(
            1,
            center,
            mass=15,
            radius=10,
        ),
        circle(
            2,
            Vec2(235, 5),
        ),
        slope.to_body(-1),
        flat_ground(
            200,
            500,
            identifier=-2,
        ),
    )

    return bodies, {2: pig(2)}, 233.456866, 4.0


def collision_chain():
    bodies = (
        circle(
            1,
            Vec2(-30, 0),
            velocity=Vec2(500, 0),
            mass=10,
            restitution=1,
        ),
        circle(
            2,
            Vec2(0, 0),
            mass=10,
            restitution=1,
        ),
        circle(
            3,
            Vec2(40, 0),
        ),
    )

    return bodies, {3: pig(3)}, 0.0, 0.5


def main():
    scenarios = (
        ("DIRECT PIG IMPACT", direct_pig),
        (
            "WOOD IMPACT",
            lambda: material_impact(Material.WOOD),
        ),
        (
            "ICE IMPACT",
            lambda: material_impact(Material.ICE),
        ),
        (
            "STONE IMPACT",
            lambda: material_impact(Material.STONE),
        ),
        ("RESTING PIG", resting_pig),
        ("ROLLING IMPACT", rolling_impact),
        ("INDIRECT COLLISION CHAIN", collision_chain),
    )

    reports = []

    for name, factory in scenarios:
        timings = []

        result = None

        for _ in range(3):
            bodies, entities, gravity, duration = factory()

            world = SimulationWorld(
                bodies,
                SimulationConfig(gravity=gravity),
            )

            destruction = DynamicDestruction(
                world,
                entities,
            )

            started = perf_counter()

            result = destruction.simulate(duration)

            timings.append((perf_counter() - started) * 1000)

        elapsed = median(timings)

        print(f"\n========== {name} ==========")
        print(f"Duration: {duration:.3f}s")
        print(f"Runtime: {elapsed:.3f}ms")
        print(f"Collision events: {len(result.simulation.events)}")
        print(f"Damage events: {len(result.damage_events)}")
        print(f"Destroyed blocks: {sorted(result.destroyed_blocks)}")
        print(f"Eliminated pigs: {sorted(result.eliminated_pigs)}")
        print(f"Reward: {result.reward}")
        print(f"Substep limit reached: {result.simulation.substep_limit_reached}")

        for event in result.damage_events:
            if not event.removed:
                continue

            print(
                f"Removed: {event.target_id} | "
                f"Source: {event.source_id} | "
                f"Speed: {event.impact_speed:.3f} | "
                f"Impulse: {event.impulse:.3f}"
            )

        reports.append(
            {
                "scenario": name,
                "runtime_ms": elapsed,
                "reward": result.reward,
                "destroyed_blocks": sorted(result.destroyed_blocks),
                "eliminated_pigs": sorted(result.eliminated_pigs),
                "damage_events": [asdict(event) for event in result.damage_events],
                "simulation": asdict(result.simulation),
            }
        )

        if name == "RESTING PIG":
            assert not result.eliminated_pigs

        if name == "DIRECT PIG IMPACT":
            assert result.eliminated_pigs == {2}

        if name == "INDIRECT COLLISION CHAIN":
            assert result.eliminated_pigs == {3}

    output = Path("data/evaluation/dynamic_destruction.json")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(json.dumps(reports, indent=2))

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
