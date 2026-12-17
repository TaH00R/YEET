from math import inf
from random import Random

import pytest

from yeet.world.geometry import BoundingBox
from yeet.world.identity_resolution import (
    IdentityResolutionConfig,
    IdentityResolvedRegistry,
    identity_pair,
    resolve_global,
)
from yeet.world.registry import (
    EntityCategory,
    RegistryConfig,
    RegistryObservation,
    TrackKey,
)


def observation(
    track_id=1,
    x=100,
    y=100,
    size=30,
    category=EntityCategory.PIG,
):
    bbox = BoundingBox(
        round(x),
        round(y),
        size,
        size,
    )

    return RegistryObservation(
        key=TrackKey(category, track_id),
        position=bbox.center,
        bbox=bbox,
    )


def update(
    registry,
    observations,
    frame,
    **kwargs,
):
    return registry.update(
        observations=observations,
        active_tracks=[obs.key for obs in observations],
        frame=frame,
        **kwargs,
    )


def test_global_assignment():
    result = resolve_global(
        [
            [0.10, 0.20],
            [0.11, 0.80],
        ]
    )

    assert {(match.row, match.column) for match in result.accepted} == {(0, 1), (1, 0)}

    assert not result.ambiguous_columns


def test_global_ambiguity():
    result = resolve_global(
        [
            [0.10, 0.11],
            [0.11, 0.10],
        ]
    )

    assert not result.accepted

    assert set(result.ambiguous_columns) == {0, 1}


def test_exact_tie_rejected():
    result = resolve_global(
        [
            [0.1, 0.1],
            [0.1, 0.1],
        ],
        margin=0.0,
    )

    assert not result.accepted


def test_necessary_assignment():
    result = resolve_global(
        [
            [0.1, 0.2],
            [0.15, inf],
        ]
    )

    assert len(result.accepted) == 2

    assert {(match.row, match.column) for match in result.accepted} == {(0, 1), (1, 0)}


def test_empty_assignment():
    result = resolve_global([])

    assert not result.accepted
    assert not result.ambiguous_columns


def test_empty_columns():
    result = resolve_global(
        [
            [],
            [],
        ]
    )

    assert not result.accepted


def test_all_forbidden():
    result = resolve_global(
        [
            [inf, inf],
            [inf, inf],
        ]
    )

    assert not result.accepted


@pytest.mark.parametrize(
    "margin",
    [0.0, 0.01, 0.03, 0.05, 0.1],
)
def test_unambiguous_match(margin):
    result = resolve_global(
        [
            [0.1, 0.8],
            [0.8, 0.1],
        ],
        margin=margin,
    )

    assert len(result.accepted) == 2


def test_basic_registry_creation():
    registry = IdentityResolvedRegistry()

    result = update(
        registry,
        [observation()],
        1,
    )

    assert result.created == (1,)

    estimate = registry.estimate_count(EntityCategory.PIG)

    assert estimate.registry_count == 1
    assert estimate.visible_count == 1
    assert estimate.adjusted_expected_count > 0.95


def test_reidentification():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [observation()],
        1,
    )

    update(registry, [], 2)

    result = update(
        registry,
        [observation(track_id=2)],
        3,
    )

    assert len(result.reidentified) == 1
    assert not result.created
    assert len(registry.entities) == 1


def test_multiple_global_matches():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [
            observation(track_id=1, x=100),
            observation(track_id=2, x=140),
        ],
        1,
    )

    update(registry, [], 2)

    result = update(
        registry,
        [
            observation(track_id=3, x=138),
            observation(track_id=4, x=102),
        ],
        3,
    )

    assert len(result.reidentified) == 2
    assert not result.created


def test_distinct_simultaneous_entities():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [
            observation(track_id=1, x=100),
            observation(track_id=2, x=105),
        ],
        1,
    )

    assert (1, 2) in registry.distinct_pairs

    estimate = registry.estimate_count(EntityCategory.PIG)

    assert estimate.visible_count == 2
    assert len(estimate.groups) == 2


def test_ambiguous_identity_creates_aliases():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [
            observation(track_id=1, x=100),
            observation(track_id=2, x=120),
        ],
        1,
    )

    update(registry, [], 2)

    result = update(
        registry,
        [observation(track_id=3, x=110)],
        3,
    )

    assert result.created == (3,)
    assert len(result.ambiguous) == 1

    pairs = {(alias.first_id, alias.second_id) for alias in registry.aliases}

    assert (1, 3) in pairs
    assert (2, 3) in pairs


def test_aliases_do_not_merge_history():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [
            observation(track_id=1, x=100),
            observation(track_id=2, x=120),
        ],
        1,
    )

    update(registry, [], 2)

    update(
        registry,
        [observation(track_id=3, x=110)],
        3,
    )

    assert len(registry.entities) == 3

    estimate = registry.estimate_count(EntityCategory.PIG)

    assert estimate.registry_count == 3
    assert len(estimate.groups) == 2

    assert estimate.adjusted_expected_count < estimate.raw_expected_count


def test_no_transitive_alias_merging():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [
            observation(track_id=1, x=100),
            observation(track_id=2, x=120),
        ],
        1,
    )

    update(registry, [], 2)

    update(
        registry,
        [observation(track_id=3, x=110)],
        3,
    )

    estimate = registry.estimate_count(EntityCategory.PIG)

    for group in estimate.groups:
        assert not (1 in group and 2 in group)


def test_temporal_expiration_preserves_history():
    registry = IdentityResolvedRegistry(
        IdentityResolutionConfig(
            maximum_count_age=10,
        )
    )

    update(
        registry,
        [observation()],
        1,
    )

    update(registry, [], 20)

    estimate = registry.estimate_count(EntityCategory.PIG)

    assert estimate.registry_count == 1
    assert estimate.stale_count == 1
    assert estimate.eligible_count == 0
    assert estimate.adjusted_expected_count == 0.0

    assert not registry.get(1).destroyed


def test_long_gap_alias_hypothesis():
    registry = IdentityResolvedRegistry(
        IdentityResolutionConfig(
            registry=RegistryConfig(
                max_reidentification_age=5,
            ),
            maximum_count_age=100,
        )
    )

    update(
        registry,
        [observation()],
        1,
    )

    update(registry, [], 10)

    result = update(
        registry,
        [observation(track_id=2)],
        11,
    )

    assert result.created == (2,)
    assert len(registry.aliases) == 1

    estimate = registry.estimate_count(EntityCategory.PIG)

    assert len(estimate.groups) == 1


def test_destroyed_entities_excluded():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [observation()],
        1,
    )

    registry.confirm_destroyed(1)

    estimate = registry.estimate_count(EntityCategory.PIG)

    assert estimate.registry_count == 0
    assert estimate.raw_expected_count == 0.0
    assert estimate.adjusted_expected_count == 0.0


def test_destroyed_identity_not_alias_candidate():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [observation()],
        1,
    )

    registry.confirm_destroyed(1)

    update(
        registry,
        [observation(track_id=2)],
        2,
    )

    assert not registry.aliases


def test_category_separation():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [observation()],
        1,
    )

    update(registry, [], 2)

    update(
        registry,
        [
            observation(
                track_id=2,
                category=EntityCategory.BLOCK,
            )
        ],
        3,
    )

    assert not registry.aliases

    pigs = registry.estimate_count(EntityCategory.PIG)

    blocks = registry.estimate_count(EntityCategory.BLOCK)

    assert pigs.registry_count == 1
    assert blocks.registry_count == 1


def test_distant_entity_not_alias():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [observation()],
        1,
    )

    update(registry, [], 2)

    update(
        registry,
        [observation(track_id=2, x=500)],
        3,
    )

    assert not registry.aliases


def test_reset():
    registry = IdentityResolvedRegistry()

    update(
        registry,
        [
            observation(track_id=1, x=100),
            observation(track_id=2, x=120),
        ],
        1,
    )

    update(registry, [], 2)

    update(
        registry,
        [observation(track_id=3, x=110)],
        3,
    )

    registry.reset()

    assert registry.frame == 0
    assert not registry.entities
    assert not registry.aliases
    assert not registry.distinct_pairs


@pytest.mark.parametrize("seed", range(20))
def test_sparse_scene_identity_retention(seed):
    rng = Random(seed)

    registry = IdentityResolvedRegistry()

    positions = [100 + i * 100 for i in range(10)]

    frame = 1
    next_id = 1

    for _ in range(10):
        observations = []

        for x in positions:
            observations.append(
                observation(
                    track_id=next_id,
                    x=x + rng.randint(-5, 5),
                    y=100 + rng.randint(-5, 5),
                )
            )

            next_id += 1

        rng.shuffle(observations)

        update(
            registry,
            observations,
            frame,
        )

        frame += 1

        update(registry, [], frame)

        frame += 1

    assert len(registry.entities) == 10


@pytest.mark.parametrize("seed", range(20))
def test_count_group_invariants(seed):
    rng = Random(seed)

    registry = IdentityResolvedRegistry()

    next_id = 1
    frame = 1

    for _ in range(10):
        observations = []

        for i in range(5):
            observations.append(
                observation(
                    track_id=next_id,
                    x=100 + i * 25 + rng.randint(-10, 10),
                )
            )

            next_id += 1

        update(
            registry,
            observations,
            frame,
        )

        frame += 1

        estimate = registry.estimate_count(EntityCategory.PIG)

        assigned = [entity_id for group in estimate.groups for entity_id in group]

        assert len(assigned) == len(set(assigned))

        assert (
            estimate.adjusted_expected_count <= estimate.eligible_expected_count + 1e-9
        )

        assert estimate.eligible_expected_count <= estimate.raw_expected_count + 1e-9

        for group in estimate.groups:
            active = [
                entity_id
                for entity_id in group
                if registry.get(entity_id).current_track is not None
            ]

            assert len(active) <= 1

            for i, first in enumerate(group):
                for second in group[i + 1 :]:
                    assert identity_pair(first, second) not in registry.distinct_pairs

        update(registry, [], frame)

        frame += 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"global_margin": -0.1},
        {"global_margin": 1.1},
        {"maximum_match_cost": 2.0},
        {"maximum_alias_distance": 0.0},
        {"maximum_alias_distance": float("inf")},
        {"maximum_count_age": 0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        IdentityResolutionConfig(**kwargs)
