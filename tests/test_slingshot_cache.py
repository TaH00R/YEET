import cv2
import numpy as np
import pytest

from yeet.vision.detectors.slingshot import SlingshotDetection
from yeet.vision.slingshot_cache import (
    CacheReason,
    SlingshotCache,
    SlingshotCacheConfig,
    normalized_mad,
)


@pytest.fixture
def image():
    image = np.full(
        (300, 500, 3),
        (210, 190, 160),
        dtype=np.uint8,
    )

    cv2.rectangle(
        image,
        (100, 120),
        (130, 200),
        (40, 100, 170),
        -1,
    )

    return image


@pytest.fixture
def detection():
    return SlingshotDetection(
        bbox=(100, 120, 30, 80),
        anchor=(115.0, 108.0),
        score=0.9,
        scale=1.0,
        method="silhouette",
    )


@pytest.fixture
def cache():
    return SlingshotCache()


@pytest.fixture
def populated(cache, image, detection):
    cache.store(
        image,
        detection,
        context="level-1",
        timestamp=0.0,
    )

    return cache


def lookup(cache, image, timestamp=0.1, context="level-1"):
    return cache.lookup(
        image,
        context=context,
        timestamp=timestamp,
    )


def test_identical_signatures():
    first = np.array([0, 100, 255], dtype=np.uint8)

    assert normalized_mad(first, first) == 0


def test_maximum_difference():
    first = np.zeros((10, 10), dtype=np.uint8)

    second = np.full(
        (10, 10),
        255,
        dtype=np.uint8,
    )

    assert normalized_mad(first, second) == 1


def test_mad_no_unsigned_underflow():
    first = np.array([[0]], dtype=np.uint8)
    second = np.array([[100]], dtype=np.uint8)

    assert normalized_mad(first, second) == pytest.approx(100 / 255)

    assert normalized_mad(second, first) == pytest.approx(100 / 255)


def test_invalid_signature_dimensions():
    first = np.zeros((10, 10), dtype=np.uint8)
    second = np.zeros((20, 20), dtype=np.uint8)

    with pytest.raises(ValueError):
        normalized_mad(first, second)


def test_empty_cache(cache, image):
    result = lookup(cache, image)

    assert not result.hit
    assert result.reason == CacheReason.EMPTY
    assert cache.stats.misses == 1


def test_identical_frame(populated, image, detection):
    result = lookup(populated, image)

    assert result.hit
    assert result.reason == CacheReason.HIT
    assert result.detection == detection
    assert result.global_difference == 0
    assert result.local_difference == 0


def test_small_remote_change(populated, image):
    image[10:15, 400:405] = 0

    result = lookup(populated, image)

    assert result.hit


def test_context_change(populated, image):
    result = lookup(
        populated,
        image,
        context="level-2",
    )

    assert not result.hit
    assert result.reason == CacheReason.CONTEXT_CHANGED
    assert not populated.populated


def test_frame_dimensions_changed(populated):
    image = np.zeros(
        (600, 1000, 3),
        dtype=np.uint8,
    )

    result = lookup(populated, image)

    assert result.reason == CacheReason.FRAME_SIZE_CHANGED


def test_global_change(populated, image):
    image[:] = 0

    result = lookup(populated, image)

    assert result.reason == CacheReason.GLOBAL_CHANGE


def test_local_change(populated, image):
    image[120:200, 100:130] = 0

    result = lookup(populated, image)

    assert result.reason == CacheReason.LOCAL_CHANGE


def test_expiration(populated, image):
    result = lookup(
        populated,
        image,
        timestamp=1.0,
    )

    assert result.reason == CacheReason.EXPIRED
    assert not result.hit


def test_reverse_timestamp(cache, image, detection):
    cache.store(
        image,
        detection,
        context="level-1",
        timestamp=10.0,
    )

    result = lookup(
        cache,
        image,
        timestamp=9.0,
    )

    assert result.reason == CacheReason.TIME_REVERSED


def test_reuse_limit(image, detection):
    cache = SlingshotCache(
        SlingshotCacheConfig(
            max_reuses=2,
        )
    )

    cache.store(
        image,
        detection,
        context="level-1",
        timestamp=0.0,
    )

    assert lookup(cache, image, timestamp=0.1).hit
    assert lookup(cache, image, timestamp=0.2).hit

    result = lookup(
        cache,
        image,
        timestamp=0.3,
    )

    assert result.reason == CacheReason.REUSE_LIMIT


def test_reference_does_not_drift(populated, image):
    original = image.copy()

    for index in range(1, 7):
        image[:] = original - index

        assert lookup(
            populated,
            image,
            timestamp=index * 0.01,
        ).hit

    image[:] = original - 7

    result = lookup(
        populated,
        image,
        timestamp=0.07,
    )

    assert result.reason == CacheReason.GLOBAL_CHANGE


def test_cached_signatures_are_independent(
    populated,
    image,
):
    image[120:200, 100:130] = 0

    result = lookup(populated, image)

    assert not result.hit


def test_invalidate(populated):
    assert populated.populated

    populated.invalidate()

    assert not populated.populated
    assert populated.stats.invalidations == 1


def test_reset(populated, image):
    lookup(populated, image)

    populated.reset()

    assert not populated.populated
    assert populated.stats.hits == 0
    assert populated.stats.misses == 0
    assert populated.stats.stores == 0
    assert populated.stats.invalidations == 0


def test_cache_statistics(cache, image, detection):
    lookup(cache, image)

    cache.store(
        image,
        detection,
        context="level-1",
        timestamp=0.0,
    )

    lookup(cache, image)
    lookup(cache, image)

    stats = cache.stats

    assert stats.requests == 3
    assert stats.hits == 2
    assert stats.misses == 1
    assert stats.stores == 1
    assert stats.hit_rate == pytest.approx(2 / 3)


def test_empty_statistics(cache):
    assert cache.stats.requests == 0
    assert cache.stats.hit_rate == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"signature_width": 0},
        {"signature_height": -1},
        {"global_threshold": -0.1},
        {"global_threshold": 1.1},
        {"local_threshold": float("nan")},
        {"max_reuses": -1},
        {"max_age": 0},
        {"max_age": float("inf")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SlingshotCacheConfig(**kwargs)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 4), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.float32),
        np.zeros((0, 0, 3), dtype=np.uint8),
    ],
)
def test_invalid_frame(cache, image):
    with pytest.raises(ValueError):
        lookup(cache, image)
