from dataclasses import replace
from math import isinf

import pytest

from yeet.world.geometry import BoundingBox
from yeet.world.registry import (
    EntityCategory,
    EntityRegistry,
    RegistryConfig,
    RegistryObservation,
    TrackKey,
    reidentification_cost,
)


def observation(
    track_id=1,
    x=100,
    y=100,
    category=EntityCategory.PIG,
    size=30,
    score=1.0,
):
    bbox = BoundingBox(x, y, size, size)

    return RegistryObservation(
        key=TrackKey(category, track_id),
        position=bbox.center,
        bbox=bbox,
        score=score,
    )


def update(
    registry,
    observations,
    frame,
    active=None,
    **kwargs,
):
    keys = [item.key for item in observations] if active is None else active

    return registry.update(
        observations,
        keys,
        frame,
        **kwargs,
    )


def dormant_registry(config=None):
    registry = EntityRegistry(config or RegistryConfig())

    update(registry, [observation()], 1)
    update(registry, [], 2)

    return registry


def test_initial_registry():
    registry = EntityRegistry()

    assert registry.frame == 0
    assert not registry.entities


def test_create_entity():
    registry = EntityRegistry()
    obs = observation()

    result = update(
        registry,
        [obs],
        1,
    )

    assert result.created == (1,)
    assert len(result.snapshot.entities) == 1

    entity = registry.get(1)

    assert entity.id == 1
    assert entity.position == obs.position
    assert entity.category == EntityCategory.PIG
    assert entity.current_track == obs.key
    assert entity.visible
    assert entity.probability > 0.95


def test_persistent_identity():
    registry = EntityRegistry()

    update(registry, [observation()], 1)

    result = update(
        registry,
        [observation(x=105)],
        2,
    )

    assert not result.created
    assert len(registry.entities) == 1
    assert registry.get(1).observation_count == 2


def test_category_namespaces():
    registry = EntityRegistry()

    observations = [observation(category=category) for category in EntityCategory]

    result = update(
        registry,
        observations,
        1,
    )

    assert len(result.created) == 3

    assert {entity.category for entity in registry.entities} == set(EntityCategory)


@pytest.mark.parametrize("frames", [1, 2, 5, 10, 50])
def test_existence_survives_track_expiration(frames):
    registry = EntityRegistry()

    update(registry, [observation()], 1)

    original = registry.get(1)

    for frame in range(2, frames + 2):
        update(registry, [], frame)

    entity = registry.get(1)

    assert entity.dormant
    assert entity.current_track is None
    assert not entity.destroyed

    assert entity.probability == original.probability


def test_occluded_active_track():
    registry = EntityRegistry()

    obs = observation()

    update(registry, [obs], 1)

    result = update(
        registry,
        [],
        2,
        active=[obs.key],
    )

    assert not result.detached
    assert not registry.get(1).visible
    assert not registry.get(1).dormant


def test_track_detachment():
    registry = EntityRegistry()
    obs = observation()

    update(registry, [obs], 1)

    result = update(registry, [], 2)

    assert result.detached == (1,)
    assert registry.get(1).dormant
    assert registry.entity_for_track(obs.key) is None


@pytest.mark.parametrize(
    "offset",
    [0, 1, 5, 10, 20, 30, 40, 45],
)
def test_reidentification(offset):
    registry = dormant_registry()

    obs = observation(
        track_id=2,
        x=100 + offset,
    )

    result = update(
        registry,
        [obs],
        3,
    )

    assert not result.created
    assert len(result.reidentified) == 1
    assert result.reidentified[0].entity_id == 1

    entity = registry.get(1)

    assert entity.current_track == obs.key
    assert entity.visible
    assert len(entity.track_history) == 2


@pytest.mark.parametrize(
    "offset",
    [46, 50, 100, 500],
)
def test_distance_gate(offset):
    registry = dormant_registry()

    result = update(
        registry,
        [observation(track_id=2, x=100 + offset)],
        3,
    )

    assert result.created == (2,)
    assert not result.reidentified


@pytest.mark.parametrize(
    "size",
    [60, 80, 100],
)
def test_size_gate(size):
    registry = dormant_registry()

    result = update(
        registry,
        [observation(track_id=2, size=size)],
        3,
    )

    assert result.created == (2,)
    assert not result.reidentified


@pytest.mark.parametrize(
    "category",
    [EntityCategory.BIRD, EntityCategory.BLOCK],
)
def test_category_gate(category):
    registry = dormant_registry()

    result = update(
        registry,
        [
            observation(
                track_id=2,
                category=category,
            )
        ],
        3,
    )

    assert result.created == (2,)
    assert not result.reidentified


def test_temporal_gate():
    registry = dormant_registry(
        RegistryConfig(
            max_reidentification_age=10,
        )
    )

    result = update(
        registry,
        [observation(track_id=2)],
        20,
    )

    assert result.created == (2,)
    assert not result.reidentified


def test_reidentification_probability_gate():
    registry = dormant_registry()

    entity = registry.get(1)

    entity = replace(
        entity,
        belief=registry.filter.initialize(0.01),
    )

    cost = reidentification_cost(
        entity,
        observation(track_id=2),
        3,
    )

    assert isinf(cost)


def test_active_track_not_reidentified():
    registry = EntityRegistry()

    first = observation(track_id=1)
    second = observation(track_id=2)

    update(registry, [first], 1)

    result = update(
        registry,
        [second],
        2,
        active=[first.key, second.key],
    )

    assert result.created == (2,)
    assert not result.reidentified


def test_ambiguous_dormant_entities():
    registry = EntityRegistry()

    update(
        registry,
        [
            observation(track_id=1, x=100),
            observation(track_id=2, x=120),
        ],
        1,
    )

    update(registry, [], 2)

    obs = observation(track_id=3, x=110)

    result = update(
        registry,
        [obs],
        3,
    )

    assert result.ambiguous == (obs.key,)
    assert result.created == (3,)
    assert not result.reidentified


def test_competing_new_tracks_are_ambiguous():
    registry = dormant_registry()

    observations = [
        observation(track_id=2, x=100),
        observation(track_id=3, x=100),
    ]

    result = update(
        registry,
        observations,
        3,
    )

    assert not result.reidentified
    assert len(result.ambiguous) == 2
    assert len(result.created) == 2


def test_mutual_preference():
    registry = dormant_registry()

    result = update(
        registry,
        [
            observation(track_id=2, x=100),
            observation(track_id=3, x=140),
        ],
        3,
    )

    assert len(result.reidentified) == 1

    assert result.reidentified[0].new_track.track_id == 2

    assert len(result.created) == 1


def test_multiple_reidentifications():
    registry = EntityRegistry()

    update(
        registry,
        [
            observation(track_id=1, x=100),
            observation(track_id=2, x=300),
        ],
        1,
    )

    update(registry, [], 2)

    result = update(
        registry,
        [
            observation(track_id=3, x=302),
            observation(track_id=4, x=102),
        ],
        3,
    )

    assert len(result.reidentified) == 2
    assert not result.created

    assert registry.get(1).current_track.track_id == 4
    assert registry.get(2).current_track.track_id == 3


def test_track_history():
    registry = EntityRegistry()

    frame = 1

    for track_id in range(1, 11):
        update(
            registry,
            [observation(track_id=track_id)],
            frame,
        )

        frame += 1

        update(registry, [], frame)

        frame += 1

    assert len(registry.entities) == 1

    entity = registry.get(1)

    assert len(entity.track_history) == 10

    assert [key.track_id for key in entity.track_history] == list(range(1, 11))


def test_evidence_epoch_deduplication():
    registry = EntityRegistry()

    update(
        registry,
        [observation()],
        1,
        evidence_epoch=1,
    )

    original = registry.get(1)

    for frame in range(2, 101):
        update(
            registry,
            [observation(x=frame + 100)],
            frame,
            evidence_epoch=1,
        )

    entity = registry.get(1)

    assert entity.observation_count == 100
    assert entity.belief.detections == 1
    assert entity.probability == original.probability


def test_new_evidence_epoch():
    registry = EntityRegistry()

    update(
        registry,
        [observation()],
        1,
        evidence_epoch=1,
    )

    update(
        registry,
        [observation()],
        2,
        evidence_epoch=2,
    )

    assert registry.get(1).belief.detections == 2


def test_missing_evidence_deduplication():
    registry = EntityRegistry()

    update(
        registry,
        [observation()],
        1,
        evidence_epoch=1,
    )

    for frame in range(2, 101):
        update(
            registry,
            [],
            frame,
            evidence_epoch=2,
            visibility={1: 1.0},
        )

    assert registry.get(1).belief.misses == 1


@pytest.mark.parametrize(
    "visibility",
    [0.1, 0.25, 0.5, 0.75, 1.0],
)
def test_missing_evidence(visibility):
    registry = EntityRegistry()

    update(registry, [observation()], 1)

    original = registry.get(1)

    update(
        registry,
        [],
        2,
        visibility={1: visibility},
    )

    entity = registry.get(1)

    assert entity.probability < original.probability
    assert entity.belief.misses == 1
    assert not entity.destroyed


def test_unobservable_entity():
    registry = EntityRegistry()

    update(registry, [observation()], 1)

    original = registry.get(1)

    update(
        registry,
        [],
        2,
        visibility={1: 0.0},
    )

    assert registry.get(1).belief == original.belief


def test_visible_entity_not_penalized():
    registry = EntityRegistry()

    update(registry, [observation()], 1)

    update(
        registry,
        [observation()],
        2,
        visibility={1: 1.0},
    )

    entity = registry.get(1)

    assert entity.belief.misses == 0
    assert entity.belief.detections == 2


def test_destruction_evidence():
    registry = EntityRegistry()

    update(registry, [observation()], 1)

    original = registry.get(1)

    updated = registry.destruction_evidence(1)

    assert updated.probability < original.probability
    assert not updated.destroyed


def test_confirmed_destruction():
    registry = EntityRegistry()

    obs = observation()

    update(registry, [obs], 1)

    entity = registry.confirm_destroyed(1)

    assert entity.destroyed
    assert entity.probability == 0.0
    assert entity.current_track is None
    assert not entity.visible

    assert registry.entity_for_track(obs.key) is None


def test_destroyed_entity_not_reidentified():
    registry = EntityRegistry()

    update(registry, [observation()], 1)

    registry.confirm_destroyed(1)

    result = update(
        registry,
        [observation(track_id=2)],
        2,
    )

    assert result.created == (2,)
    assert not result.reidentified
    assert registry.get(1).destroyed


def test_probabilistic_count():
    registry = EntityRegistry()

    update(
        registry,
        [
            observation(track_id=1, x=100),
            observation(track_id=2, x=200),
            observation(
                track_id=1,
                category=EntityCategory.BLOCK,
            ),
        ],
        1,
    )

    count = registry.snapshot().count(EntityCategory.PIG)

    expected = sum(
        entity.probability
        for entity in registry.entities
        if entity.category == EntityCategory.PIG
    )

    assert count.expected_count == pytest.approx(expected)

    assert count.most_likely_count == 2


def test_destroyed_entity_count():
    registry = EntityRegistry()

    update(registry, [observation()], 1)

    registry.confirm_destroyed(1)

    count = registry.snapshot().count(EntityCategory.PIG)

    assert count.expected_count == 0.0
    assert count.probability_empty == 1.0


def test_immutable_snapshot():
    registry = EntityRegistry()

    first = update(
        registry,
        [observation()],
        1,
    ).snapshot

    update(
        registry,
        [observation(x=200)],
        2,
    )

    assert first.entities[0].observation_count == 1

    assert first.entities[0].position != registry.get(1).position


def test_duplicate_observations_rejected():
    registry = EntityRegistry()

    obs = observation()

    with pytest.raises(ValueError):
        update(
            registry,
            [obs, obs],
            1,
        )

    assert registry.frame == 0


def test_inactive_observation_rejected():
    registry = EntityRegistry()

    with pytest.raises(ValueError):
        update(
            registry,
            [observation()],
            1,
            active=[],
        )


def test_nonmonotonic_frames():
    registry = EntityRegistry()

    update(registry, [], 1)

    with pytest.raises(ValueError):
        update(registry, [], 1)


def test_nonmonotonic_epoch():
    registry = EntityRegistry()

    update(
        registry,
        [],
        1,
        evidence_epoch=5,
    )

    with pytest.raises(ValueError):
        update(
            registry,
            [],
            2,
            evidence_epoch=4,
        )


@pytest.mark.parametrize("track_id", [0, -1, -100])
def test_invalid_track_id(track_id):
    with pytest.raises(ValueError):
        TrackKey(
            EntityCategory.PIG,
            track_id,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_reidentification_distance": 0.0},
        {"max_reidentification_distance": float("nan")},
        {"max_reidentification_age": 0},
        {"max_size_ratio": 1.0},
        {"ambiguity_margin": -0.1},
        {"detection_reliability": 2.0},
        {"absence_reliability": -1.0},
        {"distance_weight": 0.5},
        {"size_weight": -0.2},
        {"min_reidentification_probability": 2.0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        RegistryConfig(**kwargs)


def test_reset():
    registry = dormant_registry()

    registry.reset()

    assert registry.frame == 0
    assert not registry.entities

    result = update(
        registry,
        [observation()],
        1,
    )

    assert result.created == (1,)
