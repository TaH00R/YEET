from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from yeet.vision.detectors.cached_appearance import (
    CachedAppearanceClassifier,
)
from yeet.vision.detectors.entity_reconciliation import (
    EntityReconciler,
    fragment_containment,
)
from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
    VerifiedEntity,
)
from yeet.vision.detectors.queue_recovery import (
    QueueRecoveryPolicy,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)
from yeet.vision.terrain_cache import (
    CachedTerrainSegmenter,
)


def make_entity(
    kind,
    bbox,
    score=0.85,
    context="queue",
):
    return VerifiedEntity(
        kind=kind,
        bbox=bbox,
        score=score,
        margin=0.10,
        sprite_name=kind,
        original_kind=kind,
        original_bbox=bbox,
        context=context,
    )


@pytest.mark.parametrize(
    ("parent_bbox", "fragment_bbox"),
    [
        (
            (639, 816, 26, 25),
            (655, 830, 8, 7),
        ),
        (
            (640, 816, 24, 23),
            (655, 829, 8, 7),
        ),
        (
            (678, 816, 25, 24),
            (693, 830, 8, 7),
        ),
        (
            (678, 804, 25, 24),
            (693, 817, 8, 7),
        ),
    ],
)
def test_real_beak_regressions(
    parent_bbox,
    fragment_bbox,
):
    parent = make_entity(
        "red",
        parent_bbox,
    )

    fragment = make_entity(
        "yellow",
        fragment_bbox,
        score=0.78,
    )

    result = EntityReconciler().reconcile((parent, fragment))

    assert result.entities == (parent,)
    assert result.removed_count == 1


def test_containment():
    parent = make_entity(
        "red",
        (10, 10, 30, 30),
    )

    fragment = make_entity(
        "yellow",
        (15, 15, 5, 5),
    )

    assert (
        fragment_containment(
            fragment,
            parent,
        )
        == 1.0
    )


def test_adjacent_birds_preserved():
    first = make_entity(
        "red",
        (10, 10, 25, 25),
    )

    second = make_entity(
        "yellow",
        (36, 10, 20, 20),
    )

    result = EntityReconciler().reconcile((first, second))

    assert result.removed_count == 0
    assert len(result.entities) == 2


def test_overlapping_full_birds_preserved():
    first = make_entity(
        "red",
        (10, 10, 25, 25),
    )

    second = make_entity(
        "yellow",
        (22, 10, 25, 25),
    )

    result = EntityReconciler().reconcile((first, second))

    assert len(result.entities) == 2


def test_pig_preserved():
    bird = make_entity(
        "red",
        (10, 10, 30, 30),
    )

    pig = make_entity(
        "pig",
        (15, 15, 8, 8),
        context="pig",
    )

    result = EntityReconciler().reconcile((bird, pig))

    assert len(result.entities) == 2


def test_loaded_bird_preserved():
    parent = make_entity(
        "terence",
        (10, 10, 40, 40),
    )

    loaded = make_entity(
        "blue",
        (15, 15, 8, 8),
        context="loaded",
    )

    result = EntityReconciler().reconcile((parent, loaded))

    assert len(result.entities) == 2


def test_reconciliation_deterministic():
    entities = (
        make_entity("red", (10, 10, 30, 30)),
        make_entity("yellow", (15, 15, 5, 5)),
        make_entity("blue", (50, 10, 15, 15)),
    )

    reconciler = EntityReconciler()

    assert reconciler.reconcile(entities) == reconciler.reconcile(
        tuple(reversed(entities))
    )


@pytest.fixture
def desert_slingshot():
    return SlingshotDetection(
        bbox=(549, 742, 34, 72),
        anchor=(566.0, 731.2),
        score=0.5373,
        scale=1.0,
    )


def test_partial_yellow_recovery(
    desert_slingshot,
):
    candidate = EntityCandidate(
        kind="yellow",
        bbox=(471, 788, 20, 16),
        score=0.85,
    )

    assert QueueRecoveryPolicy().accepts(
        candidate=candidate,
        species="yellow",
        bbox=candidate.bbox,
        score=0.6810,
        margin=0.0289,
        slingshot=desert_slingshot,
        terrain_overlap=0.0,
    )


def test_queue_fragment_rejected(
    desert_slingshot,
):
    candidate = EntityCandidate(
        kind="orange",
        bbox=(512, 806, 5, 5),
        score=0.9,
    )

    assert not QueueRecoveryPolicy().accepts(
        candidate=candidate,
        species="yellow",
        bbox=candidate.bbox,
        score=0.7527,
        margin=0.0488,
        slingshot=desert_slingshot,
        terrain_overlap=0.0,
    )


def test_small_matching_fragment_rejected(
    desert_slingshot,
):
    candidate = EntityCandidate(
        kind="yellow",
        bbox=(512, 806, 5, 5),
        score=0.9,
    )

    assert not QueueRecoveryPolicy().accepts(
        candidate=candidate,
        species="yellow",
        bbox=candidate.bbox,
        score=0.72,
        margin=0.1,
        slingshot=desert_slingshot,
        terrain_overlap=0.0,
    )


def test_terrain_cache_hit():
    segmenter = Mock()

    segmenter.reconstruct.return_value = SimpleNamespace(
        diagnostics=SimpleNamespace(reliable=True)
    )

    cache = CachedTerrainSegmenter(segmenter)

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    first = cache.reconstruct(image)
    second = cache.reconstruct(image.copy())

    assert first is second
    assert cache.cache_info().hits == 1

    segmenter.reconstruct.assert_called_once()


def test_terrain_cache_frame_change():
    segmenter = Mock()

    segmenter.reconstruct.return_value = SimpleNamespace(
        diagnostics=SimpleNamespace(reliable=True)
    )

    cache = CachedTerrainSegmenter(segmenter)

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    cache.reconstruct(image)

    image[0, 0] = 255

    cache.reconstruct(image)

    assert segmenter.reconstruct.call_count == 2
    assert cache.cache_info().misses == 2


def test_terrain_cache_invalidation():
    segmenter = Mock()

    segmenter.reconstruct.return_value = SimpleNamespace(
        diagnostics=SimpleNamespace(reliable=True)
    )

    cache = CachedTerrainSegmenter(segmenter)

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    cache.reconstruct(image)
    cache.invalidate()
    cache.reconstruct(image)

    assert segmenter.reconstruct.call_count == 2
    assert cache.cache_info().invalidations == 1


def test_unreliable_terrain_not_cached():
    segmenter = Mock()

    segmenter.reconstruct.return_value = SimpleNamespace(
        diagnostics=SimpleNamespace(reliable=False)
    )

    cache = CachedTerrainSegmenter(segmenter)

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    cache.reconstruct(image)
    cache.reconstruct(image)

    assert segmenter.reconstruct.call_count == 2
    assert cache.cache_info().hits == 0


@pytest.fixture
def recognition_cache():
    classifier = Mock()

    classifier.templates = ()

    return CachedAppearanceClassifier(
        classifier,
        max_entries=2,
    )


@pytest.fixture
def image():
    return np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )


def test_recognition_cache_hit(
    recognition_cache,
    image,
):
    bbox = (40, 40, 10, 10)

    first = recognition_cache.classify(
        image,
        bbox,
    )

    second = recognition_cache.classify(
        image.copy(),
        bbox,
    )

    assert first is second

    assert recognition_cache.recognition_cache_info().hits == 1

    recognition_cache.classifier.classify.assert_called_once()


def test_recognition_local_change(
    recognition_cache,
    image,
):
    bbox = (40, 40, 10, 10)

    recognition_cache.classify(
        image,
        bbox,
    )

    image[45, 45] = 255

    recognition_cache.classify(
        image,
        bbox,
    )

    assert recognition_cache.classifier.classify.call_count == 2


def test_recognition_unrelated_change(
    recognition_cache,
    image,
):
    bbox = (40, 40, 10, 10)

    recognition_cache.classify(
        image,
        bbox,
    )

    image[0, 0] = 255

    recognition_cache.classify(
        image,
        bbox,
    )

    recognition_cache.classifier.classify.assert_called_once()


def test_recognition_position_change(
    recognition_cache,
    image,
):
    recognition_cache.classify(
        image,
        (40, 40, 10, 10),
    )

    recognition_cache.classify(
        image,
        (41, 40, 10, 10),
    )

    assert recognition_cache.classifier.classify.call_count == 2


def test_recognition_species_change(
    recognition_cache,
    image,
):
    bbox = (40, 40, 10, 10)

    recognition_cache.classify(
        image,
        bbox,
        species=("red",),
    )

    recognition_cache.classify(
        image,
        bbox,
        species=("yellow",),
    )

    assert recognition_cache.classifier.classify.call_count == 2


def test_recognition_cache_eviction(
    recognition_cache,
    image,
):
    for x in (10, 20, 30):
        recognition_cache.classify(
            image,
            (x, 40, 10, 10),
        )

    stats = recognition_cache.recognition_cache_info()

    assert stats.entries == 2
    assert stats.evictions == 1
