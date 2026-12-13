from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from yeet.vision.detectors.slingshot import SlingshotDetection
from yeet.vision.perception import PerceptionEngine
from yeet.world.abilities import BirdAbility, BirdSpecies
from yeet.world.entities import BirdStatus
from yeet.world.geometry import FrameSize
from yeet.world.state import (
    ObservationCoverage,
    WorldPhase,
)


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
        (150, 250),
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
def slingshot():
    return SlingshotDetection(
        bbox=(85, 110, 30, 80),
        anchor=(100.0, 100.0),
        score=0.95,
        scale=1.0,
        method="silhouette",
    )


@pytest.fixture
def locator(slingshot):
    locator = Mock()
    locator.detect.return_value = slingshot

    return locator


@pytest.fixture
def engine(locator):
    return PerceptionEngine(locator)


def analyze(engine, image, **kwargs):
    return engine.analyze(
        image,
        frame_id=1,
        timestamp=10.0,
        **kwargs,
    )


def test_perception(engine, image):
    state = analyze(
        engine,
        image,
        phase=WorldPhase.PLAYING,
        standard_rules=True,
    )

    assert state.frame_size == FrameSize(500, 300)
    assert state.frame_id == 1
    assert state.timestamp == 10.0
    assert state.bird_count == 2
    assert state.pig_count == 1
    assert state.block_count == 0
    assert state.slingshot is not None
    assert state.loaded_bird is not None
    assert state.loaded_bird.species == BirdSpecies.RED
    assert state.ready_to_plan


def test_unknown_remaining_birds(engine, image):
    state = analyze(engine, image)

    assert state.bird_count == 2
    assert state.birds_remaining is None


def test_partial_coverage(engine, image):
    state = analyze(engine, image)

    assert state.coverage.birds == ObservationCoverage.PARTIAL
    assert state.coverage.pigs == ObservationCoverage.PARTIAL
    assert state.coverage.blocks == ObservationCoverage.UNOBSERVED


def test_unknown_nonloaded_status(engine, image):
    state = analyze(engine, image)

    statuses = [bird.status for bird in state.birds]

    assert statuses.count(BirdStatus.LOADED) == 1
    assert statuses.count(BirdStatus.UNKNOWN) == 1
    assert not state.waiting_birds


def test_unique_ids(engine, image):
    state = analyze(engine, image)

    ids = [entity.id for entity in state.entities]

    assert len(ids) == len(set(ids))


def test_slingshot_detection_called(
    engine,
    image,
    locator,
):
    analyze(engine, image)

    locator.detect.assert_called_once()


def test_reuse_slingshot(
    engine,
    image,
    locator,
    slingshot,
):
    state = analyze(
        engine,
        image,
        known_slingshot=slingshot,
    )

    locator.detect.assert_not_called()

    assert state.slingshot is not None
    assert state.slingshot.reused


def test_missing_slingshot(
    engine,
    image,
    locator,
):
    locator.detect.return_value = None

    state = analyze(engine, image)

    assert state.slingshot is None
    assert state.loaded_bird is None
    assert state.bird_count == 2
    assert state.pig_count == 1
    assert not state.ready_to_plan


def test_empty_scene(engine):
    image = np.zeros(
        (300, 500, 3),
        dtype=np.uint8,
    )

    state = analyze(engine, image)

    assert state.bird_count == 0
    assert state.pig_count == 0
    assert state.loaded_bird is None
    assert not state.terminal


def test_score_metadata(engine, image):
    state = analyze(
        engine,
        image,
        score=5000,
        high_score=12000,
    )

    assert state.score == 5000
    assert state.high_score == 12000


def test_special_ability(engine, image):
    state = analyze(
        engine,
        image,
        ability_overrides={
            BirdSpecies.RED: BirdAbility.TARGETED_DASH,
        },
    )

    assert state.loaded_bird.ability.ability == BirdAbility.TARGETED_DASH


@pytest.mark.parametrize(
    "phase",
    [
        WorldPhase.MENU,
        WorldPhase.PAUSED,
        WorldPhase.LOADING,
        WorldPhase.WON,
        WorldPhase.LOST,
    ],
)
def test_skip_nonplaying_phase(
    engine,
    image,
    locator,
    phase,
):
    state = analyze(
        engine,
        image,
        phase=phase,
    )

    locator.detect.assert_not_called()

    assert state.phase == phase
    assert state.entity_count == 0
    assert state.slingshot is None
    assert not state.ready_to_plan


def test_unknown_phase(engine, image):
    state = analyze(engine, image)

    assert state.phase == WorldPhase.UNKNOWN
    assert not state.ready_to_plan


def test_input_not_modified(engine, image):
    original = image.copy()

    analyze(engine, image)

    np.testing.assert_array_equal(
        original,
        image,
    )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 4), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.float32),
        np.zeros((0, 0, 3), dtype=np.uint8),
    ],
)
def test_invalid_image(engine, image):
    with pytest.raises(ValueError):
        analyze(engine, image)
