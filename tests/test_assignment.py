from itertools import product
from math import inf, isfinite
from random import Random

import pytest

from yeet.vision.assignment import (
    hungarian,
    solve_assignment,
)


def brute_force(costs):
    n = len(costs)
    m = len(costs[0])

    best_count = -1
    best_cost = inf

    for assignment in product(
        range(-1, m),
        repeat=n,
    ):
        used = [j for j in assignment if j >= 0]

        if len(used) != len(set(used)):
            continue

        pairs = [(i, j) for i, j in enumerate(assignment) if j >= 0]

        if any(not isfinite(costs[i][j]) for i, j in pairs):
            continue

        count = len(pairs)

        cost = sum(costs[i][j] for i, j in pairs)

        if count > best_count or (count == best_count and cost < best_cost):
            best_count = count
            best_cost = cost

    return best_count, best_cost


def test_classic_assignment():
    costs = [
        [4, 1, 3],
        [2, 0, 5],
        [3, 2, 2],
    ]

    result = solve_assignment(costs)

    assert result.pairs == (
        (0, 1),
        (1, 0),
        (2, 2),
    )

    assert result.total_cost == 5


def test_greedy_counterexample():
    costs = [
        [0.10, 0.20],
        [0.11, 5.00],
    ]

    result = solve_assignment(costs)

    assert result.pairs == (
        (0, 1),
        (1, 0),
    )

    assert result.total_cost == pytest.approx(0.31)


def test_maximum_cardinality():
    costs = [
        [1, 2],
        [1, inf],
    ]

    result = solve_assignment(costs)

    assert result.pairs == (
        (0, 1),
        (1, 0),
    )

    assert result.total_cost == 3


def test_more_rows_than_columns():
    result = solve_assignment(
        [
            [1, 10],
            [10, 1],
            [5, 5],
        ]
    )

    assert result.pairs == (
        (0, 0),
        (1, 1),
    )

    assert result.unmatched_rows == (2,)
    assert not result.unmatched_columns


def test_more_columns_than_rows():
    result = solve_assignment(
        [
            [1, 5, 10],
            [5, 1, 10],
        ]
    )

    assert result.pairs == (
        (0, 0),
        (1, 1),
    )

    assert result.unmatched_columns == (2,)


def test_forbidden_associations():
    result = solve_assignment(
        [
            [inf, 2],
            [1, inf],
        ]
    )

    assert result.pairs == (
        (0, 1),
        (1, 0),
    )


def test_all_forbidden():
    result = solve_assignment(
        [
            [inf, inf],
            [inf, inf],
        ]
    )

    assert not result.pairs
    assert result.unmatched_rows == (0, 1)
    assert result.unmatched_columns == (0, 1)
    assert result.total_cost == 0


def test_empty_matrix():
    result = solve_assignment([])

    assert not result.pairs
    assert not result.unmatched_rows
    assert not result.unmatched_columns


def test_empty_rows():
    result = solve_assignment(
        [],
        column_count=3,
    )

    assert result.unmatched_columns == (
        0,
        1,
        2,
    )


def test_empty_columns():
    result = solve_assignment(
        [
            [],
            [],
            [],
        ]
    )

    assert result.unmatched_rows == (
        0,
        1,
        2,
    )


def test_deterministic_assignment():
    costs = [[1.0] * 5 for _ in range(5)]

    first = solve_assignment(costs)

    for _ in range(20):
        assert solve_assignment(costs) == first


@pytest.mark.parametrize("size", range(1, 21))
def test_diagonal_optimum(size):
    costs = [[0.0 if i == j else 100.0 for j in range(size)] for i in range(size)]

    result = solve_assignment(costs)

    assert result.total_cost == 0.0

    assert result.pairs == tuple((i, i) for i in range(size))


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize(
    "n,m",
    [(2, 2), (3, 3), (4, 4), (5, 3), (3, 5)],
)
def test_against_brute_force(seed, n, m):
    rng = Random(seed)

    costs = [
        [inf if rng.random() < 0.3 else rng.uniform(0.0, 100.0) for _ in range(m)]
        for _ in range(n)
    ]

    result = solve_assignment(costs)

    expected_count, expected_cost = brute_force(costs)

    assert len(result.pairs) == expected_count

    assert result.total_cost == pytest.approx(expected_cost)


@pytest.mark.parametrize("seed", range(10))
def test_one_to_one_constraint(seed):
    rng = Random(seed)

    costs = [[rng.uniform(0, 100) for _ in range(20)] for _ in range(20)]

    result = solve_assignment(costs)

    rows = [i for i, _ in result.pairs]
    columns = [j for _, j in result.pairs]

    assert len(rows) == len(set(rows))
    assert len(columns) == len(set(columns))


@pytest.mark.parametrize(
    "costs",
    [
        [[1, 2], [3]],
        [[float("nan")]],
        [[-1]],
        [[float("-inf")]],
    ],
)
def test_invalid_cost_matrix(costs):
    with pytest.raises(ValueError):
        solve_assignment(costs)


def test_invalid_column_count():
    with pytest.raises(ValueError):
        solve_assignment([], column_count=-1)


def test_column_count_mismatch():
    with pytest.raises(ValueError):
        solve_assignment(
            [[1, 2]],
            column_count=3,
        )


def test_hungarian_rectangular():
    result = hungarian(
        [
            [1, 10, 20],
            [10, 1, 20],
        ]
    )

    assert result == (0, 1)


def test_hungarian_negative_costs():
    result = hungarian(
        [
            [-5, -1],
            [-1, -5],
        ]
    )

    assert result == (0, 1)


def test_hungarian_insufficient_columns():
    with pytest.raises(ValueError):
        hungarian(
            [
                [1],
                [2],
            ]
        )


def test_hungarian_nonfinite_cost():
    with pytest.raises(ValueError):
        hungarian([[inf]])
