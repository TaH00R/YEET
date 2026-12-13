from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from yeet.vision.detectors.slingshot import SlingshotDetection
from yeet.vision.perception import PerceptionEngine
from yeet.vision.session import PerceptionSession
from yeet.vision.slingshot_cache import (
    CacheReason,
    SlingshotCacheConfig,
)
from yeet.world.state import WorldPhase


@pytest.fixture
def image():
    image = np.zeros(
        (300, 500, 3),
        dtype=np.uint8,
    )

    cv2.circle(
        image,
        (100, 100),
        12,
        (20, 20, 220),
        -1,
    )

    cv2.circle(
        image,
        (350, 150),
        15,
        (50, 200, 100),
        -1,
    )

    return image


@pytest.fixture
def locator():
    locator = Mock()

    locator.detect.return_value = SlingshotDetection(
        bbox=(85, 110, 30, 80),
        anchor=(100.0, 100.0),
        score=0.95,
        scale=1.0,
        method="silhouette",
    )

    return locator


@pytest.fixture
def session(locator):
    return PerceptionSession(PerceptionEngine(locator))


def analyze(
    session,
    image,
    frame_id=1,
    timestamp=0.0,
    context="level-1",
    phase=WorldPhase.PLAYING,
):
    return session.analyze(
        image,
        frame_id=frame_id,
        timestamp=timestamp,
        context=context,
        phase=phase,
        standard_rules=True,
    )


def test_first_frame(session, image, locator):
    state = analyze(session, image)

    locator.detect.assert_called_once()

    assert state.slingshot is not None
    assert not state.slingshot.reused
    assert session.cache.populated
    assert session.last_decision.reason == CacheReason.EMPTY


def test_second_frame_reuses(session, image, locator):
    first = analyze(session, image)

    second = analyze(
        session,
        image,
        frame_id=2,
        timestamp=0.1,
    )

    assert not first.slingshot.reused
    assert second.slingshot.reused

    assert first.slingshot.anchor == second.slingshot.anchor

    locator.detect.assert_called_once()

    assert session.cache.stats.hits == 1


def test_context_change_refreshes(
    session,
    image,
    locator,
):
    analyze(session, image)

    state = analyze(
        session,
        image,
        frame_id=2,
        timestamp=0.1,
        context="level-2",
    )

    assert not state.slingshot.reused
    assert locator.detect.call_count == 2

    assert session.last_decision.reason == CacheReason.CONTEXT_CHANGED


def test_expired_cache_refreshes(
    session,
    image,
    locator,
):
    analyze(session, image)

    state = analyze(
        session,
        image,
        frame_id=2,
        timestamp=1.1,
    )

    assert not state.slingshot.reused
    assert locator.detect.call_count == 2


def test_periodic_refresh(image, locator):
    session = PerceptionSession(
        PerceptionEngine(locator),
        SlingshotCacheConfig(max_reuses=2),
    )

    states = tuple(
        analyze(
            session,
            image,
            frame_id=index + 1,
            timestamp=index * 0.01,
        )
        for index in range(4)
    )

    assert [state.slingshot.reused for state in states] == [
        False,
        True,
        True,
        False,
    ]

    assert locator.detect.call_count == 2


@pytest.mark.parametrize(
    "phase",
    [
        WorldPhase.PAUSED,
        WorldPhase.MENU,
        WorldPhase.LOADING,
        WorldPhase.WON,
        WorldPhase.LOST,
        WorldPhase.UNKNOWN,
    ],
)
def test_phase_invalidates(session, image, phase):
    analyze(session, image)

    analyze(
        session,
        image,
        frame_id=2,
        timestamp=0.1,
        phase=phase,
    )

    assert not session.cache.populated


def test_resume_requires_detection(
    session,
    image,
    locator,
):
    analyze(session, image)

    analyze(
        session,
        image,
        frame_id=2,
        timestamp=0.1,
        phase=WorldPhase.PAUSED,
    )

    state = analyze(
        session,
        image,
        frame_id=3,
        timestamp=0.2,
    )

    assert not state.slingshot.reused
    assert locator.detect.call_count == 2


def test_failed_refresh_clears_cache(
    session,
    image,
    locator,
):
    analyze(session, image)

    locator.detect.return_value = None

    state = analyze(
        session,
        image,
        frame_id=2,
        timestamp=1.1,
    )

    assert state.slingshot is None
    assert not session.cache.populated


def test_explicit_invalidation(
    session,
    image,
    locator,
):
    analyze(session, image)

    session.invalidate()

    state = analyze(
        session,
        image,
        frame_id=2,
        timestamp=0.1,
    )

    assert not state.slingshot.reused
    assert locator.detect.call_count == 2


def test_duplicate_frame_id(session, image):
    analyze(session, image)

    with pytest.raises(ValueError):
        analyze(
            session,
            image,
            frame_id=1,
            timestamp=0.1,
        )


def test_reverse_time(session, image):
    analyze(
        session,
        image,
        timestamp=1.0,
    )

    with pytest.raises(ValueError):
        analyze(
            session,
            image,
            frame_id=2,
            timestamp=0.5,
        )


def test_reset(session, image, locator):
    analyze(session, image)

    session.reset()

    state = analyze(session, image)

    assert not state.slingshot.reused
    assert session.cache.stats.stores == 1
    assert locator.detect.call_count == 2


def test_snapshot_independence(session, image):
    first = analyze(session, image)

    second = analyze(
        session,
        image,
        frame_id=2,
        timestamp=0.1,
    )

    assert first.frame_id == 1
    assert second.frame_id == 2

    assert not first.slingshot.reused
    assert second.slingshot.reused
