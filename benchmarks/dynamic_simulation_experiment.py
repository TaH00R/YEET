import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

from yeet.physics.rigid_body import BodyShape, RigidBody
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
    identifier,
    position,
    radius=8,
    velocity=ZERO,
    mass=2,
    restitution=0,
    friction=0.6,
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


def block(
    identifier,
    position,
    width,
    height,
    mass=5,
    static=False,
):
    return RigidBody(
        identifier=identifier,
        shape=BodyShape.RECTANGLE,
        position=position,
        mass=mass,
        width=width,
        height=height,
        static=static,
        restitution=0,
        friction=0.8,
    )


def free_fall_scene():
    return (
        circle(1, Vec2(0, 100)),
        flat_ground(-500, 500),
    )


def rolling_scene():
    slope = TerrainSegment(Vec2(0, 100), Vec2(200, 0))

    center = slope.start + (slope.end - slope.start) * 0.2 + slope.normal * 10

    return (
        circle(1, center, radius=10, mass=8),
        *terrain_from_points(
            (
                Vec2(-100, 100),
                Vec2(0, 100),
                Vec2(200, 0),
                Vec2(500, 0),
            )
        ),
    )


def stack_scene():
    return (
        flat_ground(-500, 500),
        *(
            block(
                index + 1,
                Vec2(0, 5 + index * 10),
                width=40,
                height=10,
            )
            for index in range(5)
        ),
    )


def chain_scene():
    return tuple(
        circle(
            identifier=index + 1,
            position=Vec2(index * 16, 0),
            velocity=Vec2(200, 0) if index == 0 else ZERO,
            restitution=1,
            friction=0,
        )
        for index in range(5)
    )


def structure_scene():
    return (
        flat_ground(-500, 500),
        circle(
            1,
            Vec2(-120, 20),
            velocity=Vec2(220, 20),
            mass=10,
        ),
        block(2, Vec2(0, 20), width=10, height=40),
        block(3, Vec2(40, 20), width=10, height=40),
        block(4, Vec2(20, 45), width=60, height=10, mass=8),
        circle(5, Vec2(20, 58)),
    )


def high_speed_scene():
    return (
        circle(
            1,
            Vec2(-100, 20),
            velocity=Vec2(1500, 0),
            radius=3,
            mass=10,
        ),
        block(
            2,
            Vec2(0, 20),
            width=3,
            height=100,
            static=True,
        ),
    )


def measure(factory, configuration, duration, iterations):
    timings = []
    result = None

    for _ in range(iterations):
        world = SimulationWorld(factory(), configuration)

        started = perf_counter()
        result = world.simulate(duration)

        timings.append((perf_counter() - started) * 1000)

    return result, median(timings)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--iterations",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/dynamic_simulation.json"),
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    scenarios = (
        ("FREE FALL", free_fall_scene, 233.456866, 2.0),
        ("ROLLING SLOPE", rolling_scene, 233.456866, 2.0),
        ("STACKED BLOCKS", stack_scene, 233.456866, 2.0),
        ("COLLISION CHAIN", chain_scene, 0.0, 0.5),
        ("STRUCTURE IMPACT", structure_scene, 233.456866, 2.0),
        ("HIGH SPEED IMPACT", high_speed_scene, 0.0, 0.2),
    )

    reports = []

    for name, factory, gravity, duration in scenarios:
        configuration = SimulationConfig(gravity=gravity)

        result, elapsed_ms = measure(
            factory,
            configuration,
            duration,
            args.iterations,
        )

        print(f"\n========== {name} ==========")
        print(f"Duration: {duration:.3f}s")
        print(f"Steps: {result.steps}")
        print(f"Substeps: {result.substeps}")
        print(f"Candidate pairs: {result.candidate_pairs}")
        print(f"Manifolds: {result.manifolds}")
        print(f"Collision events: {len(result.events)}")
        print(f"Maximum penetration: {result.maximum_penetration:.4f}px")
        print(f"Substep limit reached: {result.substep_limit_reached}")
        print(f"Median runtime: {elapsed_ms:.3f}ms")
        print(f"Real-time factor: {duration * 1000 / elapsed_ms:.3f}x")
        print(f"Initial energy: {result.initial.total_energy:.4f}")
        print(f"Final energy: {result.final.total_energy:.4f}")

        for body in result.final.bodies:
            if body.static:
                continue

            print(
                f"Body {body.identifier}: "
                f"Position=({body.position.x:.3f},"
                f"{body.position.y:.3f}) | "
                f"Velocity=({body.velocity.x:.3f},"
                f"{body.velocity.y:.3f}) | "
                f"Angle={body.angle:.4f} | "
                f"Angular velocity={body.angular_velocity:.4f}"
            )

        reports.append(
            {
                "scenario": name,
                "duration": duration,
                "median_runtime_ms": elapsed_ms,
                "result": asdict(result),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(json.dumps(reports, indent=2))

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
