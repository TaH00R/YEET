from collections.abc import Sequence
from dataclasses import dataclass
from math import inf, isfinite, isnan


@dataclass(frozen=True, slots=True)
class AssignmentResult:
    pairs: tuple[tuple[int, int], ...]
    unmatched_rows: tuple[int, ...]
    unmatched_columns: tuple[int, ...]
    total_cost: float


def hungarian(
    costs: Sequence[Sequence[float]],
) -> tuple[int, ...]:
    n = len(costs)

    if n == 0:
        return ()

    m = len(costs[0])

    if m < n:
        raise ValueError("Expected at least as many columns as rows")

    if any(len(row) != m for row in costs):
        raise ValueError("Ragged cost matrix")

    if any(not isfinite(value) for row in costs for value in row):
        raise ValueError("Expected finite costs")

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0

        minimum = [inf] * (m + 1)
        used = [False] * (m + 1)

        while True:
            used[j0] = True
            i0 = p[j0]

            delta = inf
            j1 = 0

            row = costs[i0 - 1]

            for j in range(1, m + 1):
                if used[j]:
                    continue

                reduced = row[j - 1] - u[i0] - v[j]

                if reduced < minimum[j]:
                    minimum[j] = reduced
                    way[j] = j0

                if minimum[j] < delta:
                    delta = minimum[j]
                    j1 = j

            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta

            j0 = j1

            if p[j0] == 0:
                break

        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

            if j0 == 0:
                break

    assignment = [-1] * n

    for j in range(1, m + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1

    return tuple(assignment)


def solve_assignment(
    costs: Sequence[Sequence[float]],
    column_count: int | None = None,
) -> AssignmentResult:
    n = len(costs)

    m = len(costs[0]) if n else 0 if column_count is None else column_count

    if m < 0:
        raise ValueError("Invalid column count")

    if column_count is not None and column_count != m:
        raise ValueError("Column count mismatch")

    if any(len(row) != m for row in costs):
        raise ValueError("Ragged cost matrix")

    if any(isnan(value) or value < 0 for row in costs for value in row):
        raise ValueError("Invalid association cost")

    if n == 0 or m == 0:
        return AssignmentResult(
            pairs=(),
            unmatched_rows=tuple(range(n)),
            unmatched_columns=tuple(range(m)),
            total_cost=0.0,
        )

    maximum = max(
        (value for row in costs for value in row if isfinite(value)),
        default=0.0,
    )

    unmatched_cost = (n + 1) * (maximum + 1.0)
    forbidden_cost = (n + 1) * unmatched_cost

    if not isfinite(forbidden_cost):
        raise ValueError("Association costs too large")

    expanded = [
        [value if isfinite(value) else forbidden_cost for value in row]
        + [unmatched_cost] * n
        for row in costs
    ]

    assignment = hungarian(expanded)

    pairs = tuple(
        (i, j) for i, j in enumerate(assignment) if 0 <= j < m and isfinite(costs[i][j])
    )

    matched_rows = {i for i, _ in pairs}
    matched_columns = {j for _, j in pairs}

    return AssignmentResult(
        pairs=pairs,
        unmatched_rows=tuple(i for i in range(n) if i not in matched_rows),
        unmatched_columns=tuple(j for j in range(m) if j not in matched_columns),
        total_cost=sum(costs[i][j] for i, j in pairs),
    )
