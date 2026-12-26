from yeet.control.spatial_inventory import (
    InventoryFrame,
    normalize_blues_queue,
    resolve_spatial_inventory,
)
from yeet.world.geometry import BoundingBox

LEFT = BoundingBox(20, 100, 16, 16)
RIGHT = BoundingBox(38, 103, 12, 14)
BRIDGE = BoundingBox(30, 98, 12, 14)

LOADED = BoundingBox(100, 40, 16, 16)


def frame(*queue):
    return InventoryFrame(
        queue,
        LOADED,
        "blues",
        0,
    )


def test_intermittent_bridge_suppressed():
    frames = (
        frame(LEFT, RIGHT),
        frame(LEFT, RIGHT, BRIDGE),
    ) * 4

    result = resolve_spatial_inventory(
        frames,
        minimum_track_support=3,
    )

    assert result.stable
    assert result.observation.birds == 3


def test_persistent_middle_not_discarded():
    frames = (frame(LEFT, RIGHT, BRIDGE),) * 8

    normalized = normalize_blues_queue(frames)

    assert all(len(item.queue) == 3 for item in normalized)


def test_vertical_animation():
    raised = BoundingBox(20, 84, 16, 16)

    frames = (
        frame(LEFT, RIGHT),
        frame(raised, RIGHT),
    ) * 4

    result = resolve_spatial_inventory(
        frames,
        minimum_track_support=3,
    )

    assert result.stable
    assert result.observation.birds == 3


def test_distinct_neighbor_preserved():
    extra = BoundingBox(60, 100, 14, 14)

    result = resolve_spatial_inventory(
        (frame(LEFT, RIGHT, extra),) * 8,
        minimum_track_support=3,
    )

    assert result.stable
    assert result.observation.birds == 4
