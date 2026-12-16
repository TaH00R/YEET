from random import Random

import pytest

from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.rigid_broadphase import (
    brute_force_pairs,
    sweep_and_prune,
)
from yeet.physics.vector import Vec2


def make_bodies(count, seed, area=200):
    random = Random(seed)

    bodies = []

    for index in range(count):
        shape = random.choice(tuple(BodyShape))

        width = random.uniform(5, 30)

        height = width if shape is BodyShape.CIRCLE else random.uniform(5, 30)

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
                mass=1,
                angle=random.uniform(-3.14, 3.14),
                static=random.random() < 0.2,
            )
        )

    return tuple(bodies)


def identifiers(pairs):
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


@pytest.mark.parametrize(
    "count",
    [0, 1, 2, 10, 25, 50, 100],
)
@pytest.mark.parametrize(
    "seed",
    [1, 2, 3],
)
def test_sweep_matches_brute_force(count, seed):
    bodies = make_bodies(
        count,
        seed,
    )

    expected = identifiers(brute_force_pairs(bodies))

    actual = identifiers(sweep_and_prune(bodies))

    assert actual == expected


def test_no_duplicate_pairs():
    bodies = make_bodies(
        100,
        42,
    )

    pairs = sweep_and_prune(bodies)

    assert len(pairs) == len(identifiers(pairs))


def test_deterministic_pair_order():
    bodies = make_bodies(
        50,
        42,
    )

    first = sweep_and_prune(bodies)

    second = sweep_and_prune(reversed(bodies))

    assert first == second


def test_no_static_pairs():
    bodies = make_bodies(
        100,
        42,
    )

    assert all(
        not (first.static and second.static)
        for first, second in sweep_and_prune(bodies)
    )


def test_dense_scene():
    bodies = make_bodies(
        50,
        42,
        area=1,
    )

    assert identifiers(sweep_and_prune(bodies)) == identifiers(
        brute_force_pairs(bodies)
    )
