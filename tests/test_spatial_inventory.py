from yeet.control.post_shot_consensus import (
    InventoryObservation,
    resolve_inventory,
)
from yeet.control.spatial_inventory import (
    InventoryFrame,
    resolve_spatial_inventory,
)
from yeet.world.geometry import BoundingBox

LEFT = BoundingBox(372, 841, 21, 21)
RIGHT = BoundingBox(399, 840, 24, 24)
LOADED = BoundingBox(472, 763, 22, 21)
EXTRA = BoundingBox(344, 841, 21, 21)


def frame(*queue, blocks=8, species="red"):
    return InventoryFrame(
        queue,
        LOADED,
        species,
        blocks,
    )


def test_complementary_misses():
    frames = (
        frame(LEFT),
        frame(LEFT, RIGHT),
        frame(LEFT),
        frame(RIGHT),
    )

    raw = resolve_inventory(
        tuple(
            InventoryObservation(
                sample.birds,
                sample.blocks,
                sample.loaded_species,
            )
            for sample in frames
        )
    )

    fused = resolve_spatial_inventory(frames)

    assert raw.observation.birds == 2
    assert fused.observation.birds == 3
    assert fused.queue_support == (3, 2)


def test_real_missing_bird_not_invented():
    result = resolve_spatial_inventory(
        (frame(LEFT),) * 4,
    )

    assert result.observation.birds == 2


def test_single_extra_not_confirmed():
    frames = (
        frame(LEFT, EXTRA),
        frame(LEFT),
        frame(LEFT),
        frame(LEFT),
    )

    assert not resolve_spatial_inventory(frames).stable


def test_distinct_extra_retained():
    result = resolve_spatial_inventory(
        (frame(LEFT, RIGHT, EXTRA),) * 4,
    )

    assert result.observation.birds == 4


def test_duplicate_boxes_do_not_create_two_birds():
    result = resolve_spatial_inventory(
        (frame(LEFT, LEFT),) * 4,
    )

    assert not result.stable


def test_jitter():
    shifted = BoundingBox(
        375,
        838,
        19,
        22,
    )

    result = resolve_spatial_inventory(
        (
            frame(LEFT),
            frame(shifted),
        )
        * 2,
    )

    assert result.observation.birds == 2
    assert result.queue_support == (4,)


def test_species_disagreement():
    result = resolve_spatial_inventory(
        (
            frame(LEFT),
            frame(LEFT, species="yellow"),
        )
        * 2,
    )

    assert not result.stable


def test_block_disagreement():
    result = resolve_spatial_inventory(
        (
            frame(LEFT),
            frame(LEFT, blocks=9),
        )
        * 2,
    )

    assert not result.stable


def test_initial_discovery_requires_three_observations():
    frames = (
        frame(LEFT),
        frame(LEFT, RIGHT),
        frame(LEFT),
        frame(RIGHT),
    )

    assert not resolve_spatial_inventory(
        frames,
        minimum_track_support=3,
    ).stable

    result = resolve_spatial_inventory(
        (*frames, frame(RIGHT)),
        minimum_track_support=3,
    )

    assert result.observation.birds == 3


def test_minimum_frames():
    assert not resolve_spatial_inventory(
        (frame(LEFT),) * 3,
    ).stable


def test_first_loaded_outlier():
    outlier = InventoryFrame(
        (LEFT, RIGHT),
        BoundingBox(450, 730, 22, 21),
        "red",
        8,
    )

    result = resolve_spatial_inventory(
        (
            outlier,
            frame(LEFT, RIGHT),
            frame(LEFT, RIGHT),
            frame(LEFT, RIGHT),
        )
    )

    assert result.observation.birds == 3
    assert result.queue_support == (3, 3)
    assert result.confidence == 0.75
    assert result.loaded_box == LOADED


def test_late_loaded_outlier():
    outlier = InventoryFrame(
        (LEFT,),
        BoundingBox(450, 730, 22, 21),
        "red",
        8,
    )

    result = resolve_spatial_inventory(
        (
            frame(LEFT),
            frame(RIGHT),
            outlier,
            frame(LEFT, RIGHT),
        )
    )

    assert result.observation.birds == 3
    assert result.queue_support == (2, 2)


def test_loaded_geometry_without_majority():
    outlier = InventoryFrame(
        (LEFT,),
        BoundingBox(450, 730, 22, 21),
        "red",
        8,
    )

    result = resolve_spatial_inventory(
        (outlier, frame(LEFT)) * 2,
    )

    assert not result.stable
    assert result.reason == "unstable_loaded_geometry"


def test_unstable_context_reason():
    result = resolve_spatial_inventory(
        (
            frame(LEFT),
            frame(LEFT, species="yellow"),
        )
        * 2,
    )

    assert not result.stable
    assert result.reason == "unstable_context"


def test_vertical_queue_animation_replay():
    observations = (
        ((372, 841, 21, 21), (401, 826, 22, 22), (430, 841, 23, 22)),
        ((372, 841, 21, 21), (399, 840, 24, 24), (430, 841, 23, 22)),
        ((369, 842, 25, 21), (399, 840, 24, 24), (428, 838, 25, 24)),
        ((399, 840, 24, 24), (429, 843, 25, 21)),
        ((372, 841, 21, 21), (401, 831, 21, 21), (430, 838, 23, 22)),
        ((372, 841, 21, 21), (430, 841, 23, 22)),
        ((372, 841, 21, 21), (399, 840, 24, 24), (430, 841, 23, 22)),
        ((372, 841, 21, 21), (399, 840, 24, 24), (430, 841, 23, 22)),
        ((369, 842, 25, 21), (399, 840, 24, 24), (430, 841, 23, 22)),
        ((371, 839, 21, 21), (399, 840, 24, 24), (431, 840, 21, 21)),
        ((372, 841, 21, 21), (399, 840, 24, 24), (430, 841, 23, 22)),
        ((372, 841, 21, 21), (399, 838, 24, 24), (428, 837, 25, 24)),
    )

    frames = tuple(
        InventoryFrame(
            tuple(BoundingBox(*box) for box in boxes),
            None if index == 10 else LOADED,
            None if index == 10 else "red",
            0,
        )
        for index, boxes in enumerate(observations)
    )

    result = resolve_spatial_inventory(
        frames,
        minimum_track_support=3,
    )

    assert result.stable
    assert result.observation.birds == 4
    assert result.queue_support == (10, 10, 11)


def test_queue_animation_does_not_merge_adjacent_birds():
    high = BoundingBox(401, 826, 22, 22)
    low = BoundingBox(399, 840, 24, 24)
    neighbor = BoundingBox(430, 841, 23, 22)

    result = resolve_spatial_inventory(
        (
            frame(high, neighbor),
            frame(low, neighbor),
        )
        * 2,
    )

    assert result.stable
    assert result.observation.birds == 3
    assert result.queue_support == (4, 4)


def test_cooccurring_nearby_queue_detections_are_not_merged():
    high = BoundingBox(401, 826, 22, 22)
    low = BoundingBox(399, 840, 24, 24)

    result = resolve_spatial_inventory(
        (frame(high, low),) * 4,
    )

    assert not result.stable


def test_bird_first_seen_as_a_fragment_is_counted_once():
    fragment = BoundingBox(475, 777, 17, 14)
    hopping = BoundingBox(469, 777, 23, 21)
    settled = BoundingBox(469, 784, 22, 22)
    neighbor = BoundingBox(447, 783, 22, 22)

    result = resolve_spatial_inventory(
        (
            frame(neighbor, fragment),
            frame(neighbor, hopping),
            *(frame(neighbor, settled),) * 7,
        ),
    )

    assert result.stable
    assert result.observation.birds == 3
    assert result.queue_support == (9, 9)


def test_birds_seen_together_are_never_merged():
    first = BoundingBox(447, 783, 22, 22)
    second = BoundingBox(456, 783, 22, 22)

    result = resolve_spatial_inventory((frame(first, second),) * 4)

    assert result.observation is None or result.observation.birds == 3


HOPPING = BoundingBox(466, 771, 26, 22)
HOPPING_FRAGMENT = BoundingBox(470, 783, 14, 16)
SETTLED = BoundingBox(469, 784, 22, 22)


def test_single_double_detection_of_a_hopping_bird_is_ignored():
    result = resolve_spatial_inventory(
        (
            frame(LEFT, SETTLED),
            frame(LEFT, HOPPING, HOPPING_FRAGMENT),
            *(frame(LEFT, SETTLED),) * 7,
        ),
    )

    assert result.stable
    assert result.observation.birds == 3


def test_single_extra_detection_away_from_known_birds_still_blocks():
    elsewhere = BoundingBox(300, 784, 22, 22)

    result = resolve_spatial_inventory(
        (*(frame(LEFT, SETTLED),) * 8, frame(LEFT, SETTLED, elsewhere)),
    )

    assert not result.stable
    assert result.reason == "unconfirmed_extra_detection"


SPENT = BoundingBox(840, 818, 24, 23)


def test_spent_bird_that_disappears_is_not_counted_as_waiting():
    frames = (
        *(frame(LEFT, SETTLED, SPENT),) * 4,
        *(frame(LEFT, SETTLED),) * 5,
    )

    result = resolve_spatial_inventory(frames, allow_departures=True)

    assert result.stable
    assert result.observation.birds == 3
    assert resolve_spatial_inventory(frames).observation.birds == 4


def test_bird_missed_briefly_is_still_counted():
    frames = (
        *(frame(LEFT, SETTLED),) * 5,
        *(frame(LEFT),) * 4,
    )

    result = resolve_spatial_inventory(frames, allow_departures=True)

    assert result.observation.birds == 3


def test_spent_bird_seen_only_once_does_not_block_the_count():
    frames = (frame(LEFT, SPENT), *(frame(LEFT),) * 8)

    result = resolve_spatial_inventory(frames, allow_departures=True)

    assert result.stable
    assert result.observation.birds == 2


def test_late_extra_detection_still_blocks_the_count():
    frames = (*(frame(LEFT),) * 7, frame(LEFT, SPENT), frame(LEFT))

    result = resolve_spatial_inventory(frames, allow_departures=True)

    assert not result.stable
