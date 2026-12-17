from dataclasses import replace

import pytest

from yeet.world.entities import EntityObservation
from yeet.world.geometry import BoundingBox, Point
from yeet.world.persistent import (
    PersistentWorldConfig,
    PersistentWorldModel,
    default_tracking_config,
)


def observation(
    entity_id=1,
    x=100,
    y=100,
    score=0.95,
    size=30,
):
    bbox = BoundingBox(
        round(x),
        round(y),
        size,
        size,
    )

    return EntityObservation(
        id=entity_id,
        center=bbox.center,
        bbox=bbox,
        score=score,
    )


def confirmed_world():
    world = PersistentWorldModel()

    for _ in range(3):
        world.update(pigs=[observation()])

    return world


def moving_world():
    world = PersistentWorldModel()

    for i in range(30):
        world.update(
            pigs=[
                observation(
                    x=100 + 5 * i,
                    y=200 - 2 * i,
                )
            ]
        )

    return world


def test_empty_world():
    world = PersistentWorldModel()
    snapshot = world.snapshot()

    assert snapshot.frame == 0
    assert not snapshot.entities
    assert snapshot.estimated_pigs == 0.0


def test_default_configuration():
    config = default_tracking_config()

    assert config.tracking.min_hits == 2
    assert config.tracking.max_misses == 10
    assert config.association.assignment == "optimal"
    assert config.association.gate_probability == 0.999


def test_tentative_detection_not_registered():
    world = PersistentWorldModel()

    snapshot = world.update(pigs=[observation()]).snapshot

    assert snapshot.raw_detected_pigs == 1
    assert snapshot.visible_pigs == 0
    assert not snapshot.pigs


def test_confirmed_detection_registered():
    world = PersistentWorldModel()

    world.update(pigs=[observation()])

    result = world.update(pigs=[observation()])

    assert result.created == (1,)
    assert len(result.snapshot.pigs) == 1
    assert result.snapshot.visible_pigs == 1


def test_single_frame_false_positive():
    world = PersistentWorldModel()

    world.update(pigs=[observation()])

    for _ in range(5):
        snapshot = world.update().snapshot

    assert not snapshot.entities


def test_category_separation():
    world = PersistentWorldModel()

    for _ in range(3):
        snapshot = world.update(
            pigs=[observation()],
            birds=[observation()],
            blocks=[observation()],
        ).snapshot

    assert len(snapshot.entities) == 3
    assert len(snapshot.pigs) == 1
    assert len(snapshot.birds) == 1
    assert len(snapshot.blocks) == 1

    assert len({entity.id for entity in snapshot.entities}) == 3


def test_category_track_namespaces():
    world = PersistentWorldModel()

    for _ in range(3):
        snapshot = world.update(
            pigs=[observation()],
            birds=[observation()],
        ).snapshot

    pig = snapshot.pigs[0]
    bird = snapshot.birds[0]

    assert pig.motion.id == bird.motion.id

    assert pig.entity.current_track != bird.entity.current_track


def test_persistent_world_identity():
    world = confirmed_world()

    first = world.snapshot().pigs[0]

    result = world.update(
        pigs=[
            observation(
                entity_id=999,
                x=103,
            )
        ]
    )

    second = result.snapshot.pigs[0]

    assert first.id == second.id
    assert not result.created


def test_position_estimate():
    world = moving_world()
    entity = world.snapshot().pigs[0]

    assert entity.velocity.x == pytest.approx(
        5.0,
        abs=0.5,
    )

    assert entity.velocity.y == pytest.approx(
        -2.0,
        abs=0.5,
    )

    assert entity.visible


def test_hidden_motion_prediction():
    world = moving_world()

    before = world.snapshot().pigs[0]
    after = world.update().snapshot.pigs[0]

    assert after.id == before.id
    assert after.predicted
    assert not after.visible

    assert after.position.x == pytest.approx(before.position.x + before.velocity.x)

    assert after.position.y == pytest.approx(before.position.y + before.velocity.y)

    assert after.uncertainty > before.uncertainty


def test_prediction_is_not_observation():
    world = moving_world()

    before = world.snapshot().pigs[0]

    for _ in range(3):
        after = world.update().snapshot.pigs[0]

    assert after.last_observed_position == (before.last_observed_position)

    assert after.position != (after.last_observed_position)

    assert after.entity.observation_count == before.entity.observation_count

    assert after.entity.belief.detections == before.entity.belief.detections


@pytest.mark.parametrize(
    "missing",
    [1, 2, 5, 8, 10],
)
def test_short_occlusion(missing):
    world = confirmed_world()

    original = world.snapshot().pigs[0]

    for _ in range(missing):
        snapshot = world.update().snapshot

    assert len(snapshot.pigs) == 1
    assert not snapshot.pigs[0].destroyed

    recovered = world.update(pigs=[observation()]).snapshot.pigs[0]

    assert recovered.id == original.id
    assert recovered.visible


def test_track_expiration():
    world = confirmed_world()

    for _ in range(12):
        snapshot = world.update().snapshot

    entity = snapshot.pigs[0]

    assert entity.dormant
    assert entity.motion is None
    assert entity.velocity is None
    assert entity.uncertainty is None
    assert not entity.destroyed


def test_long_occlusion_preserves_belief():
    world = confirmed_world()

    original = world.snapshot().pigs[0]

    for _ in range(30):
        snapshot = world.update().snapshot

    entity = snapshot.pigs[0]

    assert entity.probability == original.probability
    assert entity.id == original.id


def test_reidentification_after_track_expiration():
    world = confirmed_world()

    original = world.snapshot().pigs[0]

    for _ in range(15):
        world.update()

    world.update(pigs=[observation(x=102)])

    result = world.update(pigs=[observation(x=102)])

    assert result.reidentification_count == 1
    assert not result.created

    entity = result.snapshot.pigs[0]

    assert entity.id == original.id
    assert len(entity.entity.track_history) == 2


def test_visibility_aware_absence():
    world = confirmed_world()

    before = world.snapshot().pigs[0]

    after = world.update(
        evidence_epoch=10,
        visibility={before.id: 1.0},
    ).snapshot.pigs[0]

    assert after.probability < before.probability
    assert not after.destroyed


def test_zero_visibility():
    world = confirmed_world()

    before = world.snapshot().pigs[0]

    after = world.update(
        evidence_epoch=10,
        visibility={before.id: 0.0},
    ).snapshot.pigs[0]

    assert after.probability == before.probability


def test_evidence_epochs():
    world = PersistentWorldModel(
        PersistentWorldConfig(
            evidence_epoch_length=10,
        )
    )

    for _ in range(100):
        snapshot = world.update(pigs=[observation()]).snapshot

    entity = snapshot.pigs[0]

    assert entity.entity.observation_count == 99
    assert entity.entity.belief.detections == 10


def test_explicit_evidence_epoch():
    world = PersistentWorldModel()

    for _ in range(50):
        snapshot = world.update(
            pigs=[observation()],
            evidence_epoch=1,
        ).snapshot

    entity = snapshot.pigs[0]

    assert entity.entity.belief.detections == 1
    assert entity.entity.observation_count == 49


def test_probabilistic_count():
    world = PersistentWorldModel()

    for _ in range(20):
        snapshot = world.update(
            pigs=[
                observation(1, x=100),
                observation(2, x=200),
                observation(3, x=300),
            ]
        ).snapshot

    assert snapshot.visible_pigs == 3
    assert snapshot.pig_count.registry_count == 3

    assert snapshot.estimated_pigs == pytest.approx(
        3.0,
        abs=0.02,
    )


def test_destruction_evidence():
    world = confirmed_world()

    before = world.snapshot().pigs[0]

    assert world.destruction_evidence(
        before.id,
        event_id="impact-1",
    )

    after = world.snapshot().pigs[0]

    assert after.probability < before.probability
    assert not after.destroyed


def test_duplicate_destruction_event():
    world = confirmed_world()

    entity_id = world.snapshot().pigs[0].id

    assert world.destruction_evidence(
        entity_id,
        event_id="impact-1",
    )

    before = world.snapshot().pigs[0]

    for _ in range(10):
        assert not world.destruction_evidence(
            entity_id,
            event_id="impact-1",
        )

    after = world.snapshot().pigs[0]

    assert before.probability == after.probability

    assert after.entity.belief.destruction_evidence == 1


def test_distinct_destruction_events():
    world = confirmed_world()

    entity_id = world.snapshot().pigs[0].id

    for i in range(3):
        assert world.destruction_evidence(
            entity_id,
            event_id=f"impact-{i}",
        )

    entity = world.snapshot().pigs[0]

    assert entity.entity.belief.destruction_evidence == 3


def test_zero_reliability_destruction_event():
    world = confirmed_world()

    entity_id = world.snapshot().pigs[0].id

    assert not world.destruction_evidence(
        entity_id,
        event_id="impact-1",
        reliability=0.0,
    )

    assert world.destruction_evidence(
        entity_id,
        event_id="impact-1",
        reliability=1.0,
    )


def test_confirm_destroyed():
    world = confirmed_world()

    entity_id = world.snapshot().pigs[0].id

    snapshot = world.confirm_destroyed(entity_id)

    assert len(snapshot.destroyed) == 1
    assert snapshot.estimated_pigs == 0.0

    entity = snapshot.get(entity_id)

    assert entity.destroyed
    assert entity.motion is None
    assert entity.probability == 0.0


def test_destroyed_track_suppression():
    world = confirmed_world()

    entity_id = world.snapshot().pigs[0].id

    world.confirm_destroyed(entity_id)

    for _ in range(20):
        result = world.update(pigs=[observation()])

        assert not result.created
        assert result.snapshot.estimated_pigs == 0.0

    assert len(result.snapshot.pigs) == 1
    assert result.snapshot.raw_detected_pigs == 1


def test_new_track_after_destruction():
    world = confirmed_world()

    entity_id = world.snapshot().pigs[0].id

    world.confirm_destroyed(entity_id)

    for _ in range(15):
        world.update()

    world.update(pigs=[observation(x=300)])

    result = world.update(pigs=[observation(x=300)])

    assert result.created == (2,)
    assert result.snapshot.visible_pigs == 1
    assert result.snapshot.get(1).destroyed
    assert not result.snapshot.get(2).destroyed


def test_immutable_snapshot():
    world = confirmed_world()

    first = world.snapshot()
    original = first.pigs[0].position

    world.update(pigs=[observation(x=105)])

    second = world.snapshot()

    assert first.frame < second.frame
    assert first.pigs[0].position == original

    assert second.pigs[0].position != original


def test_variable_timestep():
    world = moving_world()

    before = world.snapshot().pigs[0]

    after = world.update(
        dt=0.5,
    ).snapshot.pigs[0]

    assert after.position.x == pytest.approx(
        before.position.x + before.velocity.x * 0.5
    )


@pytest.mark.parametrize(
    "dt",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_timestep(dt):
    world = PersistentWorldModel()

    with pytest.raises(ValueError):
        world.update(dt=dt)

    assert world.frame == 0


def test_unaligned_camera_rejected():
    world = confirmed_world()

    previous = world.snapshot()

    with pytest.raises(ValueError):
        world.update(
            pigs=[observation(x=500)],
            camera_aligned=False,
        )

    assert world.snapshot() == previous


def test_invalid_visibility():
    world = confirmed_world()

    previous = world.snapshot()

    with pytest.raises(ValueError):
        world.update(visibility={1: 2.0})

    assert world.snapshot() == previous


def test_invalid_epoch():
    world = PersistentWorldModel()

    world.update(evidence_epoch=10)

    with pytest.raises(ValueError):
        world.update(evidence_epoch=9)

    assert world.frame == 1


def test_invalid_observation_type():
    world = PersistentWorldModel()

    with pytest.raises(TypeError):
        world.update(blocks=["invalid"])

    assert world.frame == 0


@pytest.mark.parametrize(
    "length",
    [0, -1, -100],
)
def test_invalid_epoch_length(length):
    with pytest.raises(ValueError):
        PersistentWorldConfig(evidence_epoch_length=length)


def test_independent_category_configurations():
    default = default_tracking_config()

    pig_config = replace(
        default,
        tracking=replace(
            default.tracking,
            min_hits=1,
        ),
    )

    world = PersistentWorldModel(
        PersistentWorldConfig(
            pig_tracking=pig_config,
        )
    )

    snapshot = world.update(
        pigs=[observation()],
        birds=[observation()],
    ).snapshot

    assert len(snapshot.pigs) == 1
    assert not snapshot.birds


def test_unknown_entity():
    world = PersistentWorldModel()

    with pytest.raises(KeyError):
        world.snapshot().get(999)


def test_reset():
    world = confirmed_world()

    world.confirm_destroyed(1)

    world.reset()

    snapshot = world.snapshot()

    assert snapshot.frame == 0
    assert not snapshot.entities
    assert snapshot.estimated_pigs == 0.0

    world.update(pigs=[observation()])

    result = world.update(pigs=[observation()])

    assert result.created == (1,)


def test_empty_updates():
    world = PersistentWorldModel()

    for i in range(1, 21):
        snapshot = world.update().snapshot

        assert snapshot.frame == i
        assert not snapshot.entities


def test_point_type():
    world = confirmed_world()

    entity = world.snapshot().pigs[0]

    assert isinstance(entity.position, Point)
    assert isinstance(entity.velocity, Point)
    assert isinstance(
        entity.last_observed_position,
        Point,
    )
