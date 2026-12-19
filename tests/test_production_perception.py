from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from yeet.vision.detectors.cached_bird_recovery import (
    CachedBirdRecovery,
)
from yeet.vision.detectors.entity_verification import (
    VerifiedEntity,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)
from yeet.vision.perception import PerceptionEngine
from yeet.vision.scene_terrain_cache import (
    SceneAwareTerrainSegmenter,
    SceneTerrainCacheConfig,
)
from yeet.world.abilities import BirdSpecies
from yeet.world.entities import BirdStatus
from yeet.world.state import WorldPhase


@pytest.fixture
def frame():
    return np.zeros(
        (600, 1000, 3),
        dtype=np.uint8,
    )


@pytest.fixture
def slingshot():
    return SlingshotDetection(
        bbox=(200, 350, 40, 90),
        anchor=(220.0, 340.0),
        score=0.95,
        scale=1.0,
    )


def make_entity(
    kind,
    bbox,
    context,
):
    return VerifiedEntity(
        kind=kind,
        bbox=bbox,
        score=0.90,
        margin=0.10,
        sprite_name=kind,
        original_kind=kind,
        original_bbox=bbox,
        context=context,
    )


@pytest.fixture
def refined_engine():
    loaded = make_entity(
        "yellow",
        (210, 330, 20, 20),
        "loaded",
    )

    queued = make_entity(
        "red",
        (280, 420, 25, 25),
        "queue",
    )

    pig = make_entity(
        "pig",
        (700, 380, 25, 25),
        "pig",
    )

    engine = Mock()

    engine.analyze.return_value = SimpleNamespace(
        birds=(loaded, queued),
        pigs=(pig,),
        loaded_bird=loaded,
    )

    return engine


def test_refined_entities_enter_world(
    frame,
    slingshot,
    refined_engine,
):
    locator = Mock()
    locator.detect.return_value = slingshot

    engine = PerceptionEngine(
        slingshot_detector=locator,
        entity_engine=refined_engine,
    )

    state = engine.analyze(
        frame,
        frame_id=1,
        timestamp=1.0,
        phase=WorldPhase.PLAYING,
        standard_rules=True,
    )

    assert len(state.birds) == 2
    assert len(state.pigs) == 1

    assert state.birds[0].species == BirdSpecies.CHUCK

    assert state.birds[0].status == BirdStatus.LOADED

    assert state.birds[1].species == BirdSpecies.RED

    assert engine.last_entity_result is not None


def test_known_slingshot_reused(
    frame,
    slingshot,
    refined_engine,
):
    locator = Mock()

    engine = PerceptionEngine(
        slingshot_detector=locator,
        entity_engine=refined_engine,
    )

    engine.analyze(
        frame,
        frame_id=1,
        timestamp=1.0,
        known_slingshot=slingshot,
    )

    locator.detect.assert_not_called()

    refined_engine.analyze.assert_called_once()


def test_refined_bypasses_legacy(
    frame,
    slingshot,
    refined_engine,
):
    locator = Mock()
    locator.detect.return_value = slingshot

    birds = Mock()
    pigs = Mock()

    engine = PerceptionEngine(
        slingshot_detector=locator,
        bird_detector=birds,
        pig_detector=pigs,
        entity_engine=refined_engine,
    )

    engine.analyze(
        frame,
        frame_id=1,
        timestamp=1.0,
    )

    birds.detect_hsv.assert_not_called()
    pigs.detect_hsv.assert_not_called()


def test_missing_slingshot_uses_legacy(
    frame,
    refined_engine,
):
    locator = Mock()
    locator.detect.return_value = None

    birds = Mock()
    pigs = Mock()

    birds.detect_hsv.return_value = SimpleNamespace(detections=())

    pigs.detect_hsv.return_value = SimpleNamespace(detections=())

    engine = PerceptionEngine(
        slingshot_detector=locator,
        bird_detector=birds,
        pig_detector=pigs,
        entity_engine=refined_engine,
    )

    engine.analyze(
        frame,
        frame_id=1,
        timestamp=1.0,
    )

    refined_engine.analyze.assert_not_called()

    birds.detect_hsv.assert_called_once()
    pigs.detect_hsv.assert_called_once()


@pytest.fixture
def terrain_cache():
    segmenter = Mock()

    segmenter.reconstruct.return_value = SimpleNamespace(
        diagnostics=SimpleNamespace(reliable=True)
    )

    return SceneAwareTerrainSegmenter(
        segmenter,
        SceneTerrainCacheConfig(
            max_age=60.0,
            max_reuses=10,
        ),
    )


def test_scene_cache_identical_frame(
    terrain_cache,
    frame,
):
    terrain_cache.reconstruct(frame)
    terrain_cache.reconstruct(frame.copy())

    assert terrain_cache.cache_info().hits == 1

    terrain_cache.segmenter.reconstruct.assert_called_once()


def test_scene_cache_small_sky_change(
    terrain_cache,
    frame,
):
    terrain_cache.reconstruct(frame)

    frame[10, 10] = 255

    terrain_cache.reconstruct(frame)

    assert terrain_cache.cache_info().hits == 1


def test_scene_cache_terrain_change(
    terrain_cache,
    frame,
):
    terrain_cache.reconstruct(frame)

    frame[450:, 100:500] = 255

    terrain_cache.reconstruct(frame)

    assert terrain_cache.cache_info().misses == 2


def test_scene_cache_global_change(
    terrain_cache,
    frame,
):
    terrain_cache.reconstruct(frame)

    frame[:] = 100

    terrain_cache.reconstruct(frame)

    assert terrain_cache.cache_info().misses == 2

    assert terrain_cache.cache_info().last_reason == "scene_changed"


def test_scene_cache_mask_change(
    terrain_cache,
    frame,
):
    mask = np.zeros(
        frame.shape[:2],
        dtype=np.uint8,
    )

    terrain_cache.reconstruct(
        frame,
        exclusion_mask=mask,
    )

    mask[300, 300] = 255

    terrain_cache.reconstruct(
        frame,
        exclusion_mask=mask,
    )

    assert terrain_cache.cache_info().last_reason == "exclusion_changed"


def test_scene_cache_reuse_limit(
    terrain_cache,
    frame,
):
    for _ in range(12):
        terrain_cache.reconstruct(frame)

    stats = terrain_cache.cache_info()

    assert stats.hits == 10
    assert stats.misses == 2


def test_scene_cache_explicit_invalidation(
    terrain_cache,
    frame,
):
    terrain_cache.reconstruct(frame)
    terrain_cache.invalidate()
    terrain_cache.reconstruct(frame)

    assert terrain_cache.cache_info().invalidations == 1

    assert terrain_cache.cache_info().misses == 2


@pytest.fixture
def recovery_cache():
    recovery = Mock()

    recovery.config = SimpleNamespace(
        backward_extent=2.0,
        forward_extent=4.0,
        upward_extent=0.8,
        downward_extent=1.6,
    )

    return CachedBirdRecovery(recovery)


def test_recovery_cache_identical(
    recovery_cache,
    frame,
    slingshot,
):
    recovery_cache.recover(
        frame,
        slingshot,
        (),
    )

    recovery_cache.recover(
        frame.copy(),
        slingshot,
        (),
    )

    assert recovery_cache.cache_info().hits == 1

    recovery_cache.recovery.recover.assert_called_once()


def test_recovery_cache_unrelated_change(
    recovery_cache,
    frame,
    slingshot,
):
    recovery_cache.recover(
        frame,
        slingshot,
        (),
    )

    frame[0, 999] = 255

    recovery_cache.recover(
        frame,
        slingshot,
        (),
    )

    assert recovery_cache.cache_info().hits == 1


def test_recovery_cache_queue_change(
    recovery_cache,
    frame,
    slingshot,
):
    recovery_cache.recover(
        frame,
        slingshot,
        (),
    )

    frame[420, 280] = 255

    recovery_cache.recover(
        frame,
        slingshot,
        (),
    )

    assert recovery_cache.cache_info().misses == 2


def test_recovery_cache_invalidation(
    recovery_cache,
    frame,
    slingshot,
):
    recovery_cache.recover(
        frame,
        slingshot,
        (),
    )

    recovery_cache.invalidate()

    recovery_cache.recover(
        frame,
        slingshot,
        (),
    )

    assert recovery_cache.cache_info().misses == 2
