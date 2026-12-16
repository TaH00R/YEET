from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.rigid_broadphase import (
    brute_force_pairs,
    sweep_and_prune,
)
from yeet.physics.rigid_collision import collide_bodies
from yeet.physics.vector import Vec2


def generate_bodies(count, seed=42, area=1000):
    random = Random(seed)

    bodies = []

    for index in range(count):
        shape = random.choice(tuple(BodyShape))

        width = random.uniform(10, 50)

        height = width if shape is BodyShape.CIRCLE else random.uniform(10, 50)

        bodies.append(
            RigidBody(
                identifier=index + 1,
                shape=shape,
                position=Vec2(
                    random.uniform(0, area),
                    random.uniform(0, area),
                ),
                width=width,
                height=height,
                mass=random.uniform(1, 10),
                angle=random.uniform(-3.14, 3.14),
                static=random.random() < 0.15,
            )
        )

    return tuple(bodies)


def pair_ids(pairs):
    return {
        tuple(
            sorted(
                (
                    first.identifier,
                    second.identifier,
                )
            )
        )
        for first, second in pairs
    }


def collision_pipeline(bodies):
    pairs = sweep_and_prune(bodies)

    manifolds = []

    for first, second in pairs:
        manifold = collide_bodies(
            first,
            second,
        )

        if manifold is not None:
            manifolds.append(manifold)

    return tuple(manifolds)


def measure(function, bodies, iterations):
    function(bodies)

    timings = []

    result = None

    for _ in range(iterations):
        started = perf_counter_ns()

        result = function(bodies)

        timings.append((perf_counter_ns() - started) / 1_000_000)

    return result, median(timings)


def main():
    for count in (16, 32, 64, 128, 256, 512):
        bodies = generate_bodies(count)

        brute, brute_ms = measure(
            brute_force_pairs,
            bodies,
            20,
        )

        sweep, sweep_ms = measure(
            sweep_and_prune,
            bodies,
            20,
        )

        manifolds, collision_ms = measure(
            collision_pipeline,
            bodies,
            20,
        )

        assert pair_ids(brute) == pair_ids(sweep)

        total_pairs = count * (count - 1) // 2

        rejection = (1 - len(sweep) / total_pairs) * 100

        contacts = sum(len(manifold.points) for manifold in manifolds)

        print(f"\n========== {count} BODIES ==========")

        print(f"Possible pairs:     {total_pairs}")
        print(f"Candidate pairs:    {len(sweep)}")
        print(f"Filtered pairs:     {rejection:.2f}%")
        print(f"Actual collisions:  {len(manifolds)}")
        print(f"Contact points:     {contacts}")
        print(f"Brute force:        {brute_ms:.4f} ms")
        print(f"Sweep and prune:    {sweep_ms:.4f} ms")
        print(f"Speedup:            {brute_ms / sweep_ms:.3f}x")
        print(f"Collision pipeline: {collision_ms:.4f} ms")
        print("Pair agreement:     100%")


if __name__ == "__main__":
    main()
