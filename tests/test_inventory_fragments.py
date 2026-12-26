from yeet.control.spatial_inventory import (
    InventoryFrame,
    resolve_spatial_inventory,
    suppress_transient_queue_fragments,
)
from yeet.world.geometry import BoundingBox

LOADED = BoundingBox(461, 657, 23, 22)
PARENT = BoundingBox(391, 710, 36, 42)
FRAGMENT = BoundingBox(401, 735, 15, 18)
DISTINCT = BoundingBox(350, 735, 15, 18)


def frame(*queue):
    return InventoryFrame(
        queue=queue,
        loaded_box=LOADED,
        loaded_species="red",
        blocks=62,
    )


def test_transient_contained_fragment():
    frames = (
        frame(PARENT, FRAGMENT),
        frame(PARENT),
        frame(PARENT),
        frame(PARENT),
    ) * 3

    filtered = suppress_transient_queue_fragments(frames)

    assert all(sample.queue == (PARENT,) for sample in filtered)

    result = resolve_spatial_inventory(frames)

    assert result.stable
    assert result.observation.birds == 2


def test_distinct_small_bird_preserved():
    frames = (
        frame(PARENT, DISTINCT),
        frame(PARENT),
        frame(PARENT),
        frame(PARENT),
    ) * 3

    assert suppress_transient_queue_fragments(frames) == frames


def test_persistent_nested_detection_preserved():
    frames = (frame(PARENT, FRAGMENT),) * 12

    assert suppress_transient_queue_fragments(frames) == frames


def test_independent_observation_preserved():
    frames = (
        frame(PARENT, FRAGMENT),
        frame(FRAGMENT),
        *([frame(PARENT)] * 10),
    )

    assert suppress_transient_queue_fragments(frames) == frames


def test_insufficient_evidence():
    frames = (
        frame(PARENT, FRAGMENT),
        frame(PARENT),
        frame(PARENT),
        frame(PARENT),
    )

    assert suppress_transient_queue_fragments(frames) == frames
