from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from math import fsum, inf, isfinite, isnan

from yeet.vision.assignment import solve_assignment
from yeet.world.existence import validate_probability
from yeet.world.registry import (
    EntityCategory,
    EntityRegistry,
    RegistryConfig,
    RegistryObservation,
    RegistryUpdate,
    TrackKey,
    WorldEntity,
    reidentification_cost,
)


@dataclass(frozen=True, slots=True)
class IdentityResolutionConfig:
    registry: RegistryConfig = field(default_factory=RegistryConfig)

    global_margin: float = 0.05
    maximum_match_cost: float = 0.85
    maximum_alias_distance: float = 60.0
    maximum_count_age: int = 120

    def __post_init__(self) -> None:
        validate_probability(self.global_margin)
        validate_probability(self.maximum_match_cost)

        if not (
            isfinite(self.maximum_alias_distance) and self.maximum_alias_distance > 0.0
        ):
            raise ValueError("Invalid alias distance")

        if type(self.maximum_count_age) is not int:
            raise TypeError("Invalid count age type")

        if self.maximum_count_age <= 0:
            raise ValueError("Invalid count age")


DEFAULT_CONFIG = IdentityResolutionConfig()


@dataclass(frozen=True, slots=True)
class AliasHypothesis:
    first_id: int
    second_id: int
    cost: float
    frame: int


@dataclass(frozen=True, slots=True)
class GlobalMatch:
    row: int
    column: int
    cost: float
    margin: float


@dataclass(frozen=True, slots=True)
class GlobalResolution:
    accepted: tuple[GlobalMatch, ...]
    ambiguous_columns: tuple[int, ...]


def resolve_global(
    costs: Sequence[Sequence[float]],
    margin: float = 0.05,
    column_count: int | None = None,
) -> GlobalResolution:
    validate_probability(margin)

    if not costs:
        return GlobalResolution((), ())

    columns = len(costs[0])

    if column_count is not None and column_count != columns:
        raise ValueError("Column count mismatch")

    if any(len(row) != columns for row in costs):
        raise ValueError("Ragged cost matrix")

    if any(isnan(value) or value < 0.0 for row in costs for value in row):
        raise ValueError("Invalid association cost")

    row_edges = {
        i: {j for j, cost in enumerate(row) if isfinite(cost)}
        for i, row in enumerate(costs)
    }

    column_edges: dict[int, set[int]] = {}

    for i, edges in row_edges.items():
        for j in edges:
            column_edges.setdefault(j, set()).add(i)

    visited_rows: set[int] = set()
    visited_columns: set[int] = set()

    accepted = []
    ambiguous = []

    for start, edges in row_edges.items():
        if not edges or start in visited_rows:
            continue

        rows: set[int] = set()
        cols: set[int] = set()

        pending = [start]

        while pending:
            i = pending.pop()

            if i in visited_rows:
                continue

            visited_rows.add(i)
            rows.add(i)

            for j in row_edges[i]:
                if j in visited_columns:
                    continue

                visited_columns.add(j)
                cols.add(j)

                pending.extend(column_edges[j] - visited_rows)

        row_indices = sorted(rows)
        col_indices = sorted(cols)

        if len(row_indices) == len(col_indices) == 1:
            i = row_indices[0]
            j = col_indices[0]

            accepted.append(
                GlobalMatch(
                    row=i,
                    column=j,
                    cost=costs[i][j],
                    margin=inf,
                )
            )

            continue

        local = [[costs[i][j] for j in col_indices] for i in row_indices]

        optimal = solve_assignment(local)
        cardinality = len(optimal.pairs)

        for row, column in optimal.pairs:
            alternative_costs = [values.copy() for values in local]

            alternative_costs[row][column] = inf

            alternative = solve_assignment(alternative_costs)

            if len(alternative.pairs) < cardinality:
                difference = inf
            else:
                difference = max(
                    0.0,
                    alternative.total_cost - optimal.total_cost,
                )

            original_row = row_indices[row]
            original_column = col_indices[column]

            if difference <= margin:
                ambiguous.append(original_column)
                continue

            accepted.append(
                GlobalMatch(
                    row=original_row,
                    column=original_column,
                    cost=costs[original_row][original_column],
                    margin=difference,
                )
            )

    accepted.sort(
        key=lambda match: (
            match.row,
            match.column,
        )
    )

    return GlobalResolution(
        accepted=tuple(accepted),
        ambiguous_columns=tuple(sorted(ambiguous)),
    )


@dataclass(frozen=True, slots=True)
class CountEstimate:
    category: EntityCategory

    visible_count: int
    registry_count: int
    eligible_count: int
    stale_count: int

    raw_expected_count: float
    eligible_expected_count: float
    adjusted_expected_count: float

    groups: tuple[tuple[int, ...], ...]

    @property
    def alias_adjustment(self) -> float:
        return self.eligible_expected_count - self.adjusted_expected_count

    @property
    def historical_adjustment(self) -> float:
        return self.raw_expected_count - self.eligible_expected_count


def identity_pair(
    first: int,
    second: int,
) -> tuple[int, int]:
    return min(first, second), max(first, second)


def estimate_groups(
    entities: Sequence[WorldEntity],
    aliases: Mapping[
        tuple[int, int],
        AliasHypothesis,
    ],
    distinct: set[tuple[int, int]],
) -> tuple[tuple[WorldEntity, ...], ...]:
    ordered = sorted(
        entities,
        key=lambda entity: (
            not entity.visible,
            entity.current_track is None,
            -entity.probability,
            -entity.last_seen_frame,
            entity.id,
        ),
    )

    groups: list[list[WorldEntity]] = []

    for entity in ordered:
        compatible = []

        for index, group in enumerate(groups):
            if entity.current_track is not None and any(
                member.current_track is not None for member in group
            ):
                continue

            pairs = [identity_pair(entity.id, member.id) for member in group]

            if any(pair in distinct for pair in pairs):
                continue

            if not all(pair in aliases for pair in pairs):
                continue

            cost = fsum(aliases[pair].cost for pair in pairs) / len(pairs)

            compatible.append((cost, index))

        if not compatible:
            groups.append([entity])
            continue

        _, index = min(compatible)

        groups[index].append(entity)

    return tuple(tuple(group) for group in groups)


class IdentityResolvedRegistry(EntityRegistry):
    def __init__(
        self,
        config: IdentityResolutionConfig = DEFAULT_CONFIG,
    ) -> None:
        super().__init__(config.registry)

        self.resolution_config = config

        self._aliases: dict[
            tuple[int, int],
            AliasHypothesis,
        ] = {}

        self._distinct: set[tuple[int, int]] = set()

        self._pending: dict[
            TrackKey,
            list[tuple[int, float]],
        ] = {}

    @property
    def aliases(self) -> tuple[AliasHypothesis, ...]:
        return tuple(self._aliases.values())

    @property
    def distinct_pairs(
        self,
    ) -> frozenset[tuple[int, int]]:
        return frozenset(self._distinct)

    def reset(self) -> None:
        super().reset()

        self._aliases.clear()
        self._distinct.clear()
        self._pending.clear()

    def _alias_cost(
        self,
        entity: WorldEntity,
        observation: RegistryObservation,
    ) -> float:
        if entity.destroyed:
            return inf

        if entity.category != observation.key.category:
            return inf

        distance = entity.position.distance_to(observation.position)

        limit = self.resolution_config.maximum_alias_distance

        if distance > limit:
            return inf

        ratio = max(
            entity.bbox.area,
            observation.bbox.area,
        ) / min(
            entity.bbox.area,
            observation.bbox.area,
        )

        if ratio > self.config.max_size_ratio:
            return inf

        return distance / limit

    def _reidentify(
        self,
        observations: Sequence[RegistryObservation],
    ) -> tuple[
        dict[TrackKey, tuple[int, float]],
        tuple[TrackKey, ...],
    ]:
        self._pending.clear()

        dormant = [entity for entity in self.entities if entity.dormant]

        costs = []

        maximum = self.resolution_config.maximum_match_cost

        for entity in dormant:
            row = []

            for observation in observations:
                cost = reidentification_cost(
                    entity,
                    observation,
                    self.frame,
                    self.config,
                )

                row.append(cost if cost <= maximum else inf)

                alias_cost = self._alias_cost(
                    entity,
                    observation,
                )

                if isfinite(alias_cost):
                    self._pending.setdefault(
                        observation.key,
                        [],
                    ).append((entity.id, alias_cost))

            costs.append(row)

        resolution = resolve_global(
            costs,
            margin=(self.resolution_config.global_margin),
            column_count=len(observations),
        )

        accepted = {
            observations[match.column].key: (
                dormant[match.row].id,
                match.cost,
            )
            for match in resolution.accepted
        }

        ambiguous = {
            observations[column].key for column in resolution.ambiguous_columns
        }

        for observation in observations:
            key = observation.key

            if key not in accepted and key in self._pending:
                ambiguous.add(key)

        return accepted, tuple(
            observation.key
            for observation in observations
            if observation.key in ambiguous
        )

    def _record_alias(
        self,
        first: int,
        second: int,
        cost: float,
    ) -> None:
        if first == second:
            return

        pair = identity_pair(first, second)

        if pair in self._distinct:
            return

        previous = self._aliases.get(pair)

        if previous is not None and previous.cost <= cost:
            return

        self._aliases[pair] = AliasHypothesis(
            first_id=pair[0],
            second_id=pair[1],
            cost=cost,
            frame=self.frame,
        )

    def _record_distinct_entities(self) -> None:
        for category in EntityCategory:
            visible = [
                entity
                for entity in self.entities
                if entity.category == category
                and entity.visible
                and not entity.destroyed
            ]

            for first, second in combinations(
                visible,
                2,
            ):
                pair = identity_pair(
                    first.id,
                    second.id,
                )

                self._distinct.add(pair)

                self._aliases.pop(
                    pair,
                    None,
                )

    def update(
        self,
        observations: Sequence[RegistryObservation],
        active_tracks: Sequence[TrackKey],
        frame: int,
        evidence_epoch: int | None = None,
        visibility: Mapping[int, float] | None = None,
    ) -> RegistryUpdate:
        result = super().update(
            observations=observations,
            active_tracks=active_tracks,
            frame=frame,
            evidence_epoch=evidence_epoch,
            visibility=visibility,
        )

        self._record_distinct_entities()

        for entity_id in result.created:
            entity = self.get(entity_id)

            candidates = self._pending.get(
                entity.current_track,
                [],
            )

            for previous_id, cost in candidates:
                self._record_alias(
                    previous_id,
                    entity.id,
                    cost,
                )

        self._pending.clear()

        return result

    def estimate_count(
        self,
        category: EntityCategory,
    ) -> CountEstimate:
        entities = [
            entity
            for entity in self.entities
            if entity.category == category and not entity.destroyed
        ]

        eligible = [
            entity
            for entity in entities
            if entity.current_track is not None
            or (
                self.frame - entity.last_seen_frame
                <= self.resolution_config.maximum_count_age
            )
        ]

        groups = estimate_groups(
            eligible,
            self._aliases,
            self._distinct,
        )

        return CountEstimate(
            category=category,
            visible_count=sum(entity.visible for entity in entities),
            registry_count=len(entities),
            eligible_count=len(eligible),
            stale_count=len(entities) - len(eligible),
            raw_expected_count=fsum(entity.probability for entity in entities),
            eligible_expected_count=fsum(entity.probability for entity in eligible),
            adjusted_expected_count=fsum(
                max(entity.probability for entity in group) for group in groups
            ),
            groups=tuple(tuple(entity.id for entity in group) for group in groups),
        )
