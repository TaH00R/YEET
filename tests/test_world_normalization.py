from dataclasses import replace

import pytest

from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
    PigVariant,
    Slingshot,
)
from yeet.world.geometry import (
    BoundingBox,
    FrameSize,
    Point,
)
from yeet.world.state import (
    ObservationCoverage,
    PerceptionCoverage,
    WorldPhase,
    WorldState,
)
from yeet.world.view_transform import normalize_world


def make_state(scale):
    pig = Pig(
        observation=EntityObservation(
            id=1,
            center=Point(
                1000 * scale,
                600 * scale,
            ),
            bbox=BoundingBox(
                round(980 * scale),
                round(580 * scale),
                round(40 * scale),
                round(40 * scale),
            ),
            score=0.95,
        ),
        variant=PigVariant.SMALL,
    )

    block = Block(
        observation=EntityObservation(
            id=2,
            center=Point(
                1000 * scale,
                670 * scale,
            ),
            bbox=BoundingBox(
                round(980 * scale),
                round(640 * scale),
                round(40 * scale),
                round(60 * scale),
            ),
            score=0.90,
        ),
        material=Material.WOOD,
        shape=ObjectShape.RECTANGLE,
        rotation=0.25,
    )

    sling = Slingshot(
        bbox=BoundingBox(
            round(480 * scale),
            round(700 * scale),
            round(40 * scale),
            round(100 * scale),
        ),
        anchor=Point(
            500 * scale,
            690 * scale,
        ),
        scale=scale,
        score=0.95,
        method="silhouette",
    )

    return WorldState(
        frame_id=1,
        timestamp=1.0,
        frame_size=FrameSize(
            round(1840 * scale),
            round(1060 * scale),
        ),
        phase=WorldPhase.PLAYING,
        pigs=(pig,),
        blocks=(block,),
        slingshot=sling,
        coverage=PerceptionCoverage(
            pigs=ObservationCoverage.COMPLETE,
            blocks=ObservationCoverage.COMPLETE,
        ),
    )


def test_identity_world():
    state = make_state(1.0)

    result = normalize_world(
        state,
        800,
    )

    assert result.state is state
    assert result.ground_y == 800
    assert result.scale == 1.0


@pytest.mark.parametrize(
    "scale",
    [0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3],
)
def test_normalized_geometry(scale):
    state = make_state(scale)

    result = normalize_world(
        state,
        800 * scale,
    )

    expected = make_state(1.0)

    for actual, reference in zip(
        result.state.entities,
        expected.entities,
        strict=True,
    ):
        assert actual.center.x == pytest.approx(reference.center.x)

        assert actual.center.y == pytest.approx(reference.center.y)

        assert actual.bbox == reference.bbox

    assert result.state.slingshot.scale == 1.0

    assert result.ground_y == pytest.approx(800)


@pytest.mark.parametrize(
    "scale",
    [0.6, 0.9, 1.0, 1.3],
)
def test_entity_metadata_preserved(scale):
    state = make_state(scale)

    result = normalize_world(
        state,
        800 * scale,
    )

    assert result.state.pigs[0].id == 1
    assert result.state.blocks[0].id == 2

    assert result.state.pigs[0].variant == PigVariant.SMALL

    assert result.state.blocks[0].material == Material.WOOD

    assert result.state.blocks[0].shape == ObjectShape.RECTANGLE

    assert result.state.blocks[0].rotation == 0.25

    assert result.state.blocks[0].score == 0.90

    assert result.state.coverage == state.coverage


def test_original_state_unchanged():
    state = make_state(0.9)

    original = state.blocks[0].bbox

    normalize_world(state, 720)

    assert state.blocks[0].bbox == original

    assert state.slingshot.scale == 0.9


@pytest.mark.parametrize(
    "scale",
    [0.6, 0.9, 1.0, 1.1, 1.3],
)
def test_execution_distance(scale):
    result = normalize_world(
        make_state(scale),
        800 * scale,
    )

    assert result.screen_pullback(59) == pytest.approx(59 * scale)


def test_missing_slingshot():
    state = replace(
        make_state(1.0),
        slingshot=None,
    )

    with pytest.raises(ValueError):
        normalize_world(state, 800)


@pytest.mark.parametrize(
    "ground",
    [-1, 2000, float("nan"), float("inf")],
)
def test_invalid_ground(ground):
    with pytest.raises(ValueError):
        normalize_world(
            make_state(1.0),
            ground,
        )


def test_relative_position_invariance():
    original = make_state(1.0)
    scaled = make_state(0.9)

    canonical = normalize_world(
        scaled,
        720,
    ).state

    expected = original.relative_position(original.pigs[0].center)

    actual = canonical.relative_position(canonical.pigs[0].center)

    assert actual.x == pytest.approx(expected.x)
    assert actual.y == pytest.approx(expected.y)
