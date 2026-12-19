import numpy as np
import pytest

from yeet.control.scene_inventory import (
    confirm_bird_count,
    retained_pig_count,
)
from yeet.world.geometry import BoundingBox


@pytest.mark.parametrize(
    ("observations", "expected"),
    [
        ((4, 4, 4), 4),
        ((3, 4, 3, 4, 4), 4),
        ((3, 3, 3, 4), None),
        ((4, 3, 4, 3), None),
        ((3, 3, 3), 3),
        ((), None),
    ],
)
def test_confirm_bird_count(observations, expected):
    assert confirm_bird_count(observations) == expected


def test_invalid_support():
    with pytest.raises(ValueError):
        confirm_bird_count((4, 4), minimum_support=1)


def test_invalid_count():
    with pytest.raises(ValueError):
        confirm_bird_count((4, 0, 4))


@pytest.fixture
def scene():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[40:60, 40:60] = (30, 200, 60)

    return image, BoundingBox(40, 40, 20, 20)


def test_missing_detection_preserves_confirmed_pig(scene):
    image, box = scene

    assert (
        retained_pig_count(
            image,
            image.copy(),
            (box,),
            (),
        )
        == 1
    )


def test_matching_detection(scene):
    image, box = scene

    assert (
        retained_pig_count(
            image,
            image.copy(),
            (box,),
            (box,),
        )
        == 1
    )


def test_destroyed_pig_invalidates_reference(scene):
    image, box = scene
    current = image.copy()
    current[40:60, 40:60] = 0

    assert (
        retained_pig_count(
            image,
            current,
            (box,),
            (),
        )
        is None
    )


def test_minor_animation(scene):
    image, box = scene
    current = image.copy()
    current[42:44, 42:44] = 255

    assert (
        retained_pig_count(
            image,
            current,
            (box,),
            (),
        )
        == 1
    )


def test_unexpected_detection(scene):
    image, box = scene

    assert (
        retained_pig_count(
            image,
            image.copy(),
            (box,),
            (BoundingBox(5, 5, 10, 10),),
        )
        is None
    )


def test_resolution_change(scene):
    image, box = scene

    assert (
        retained_pig_count(
            image,
            image[:80],
            (box,),
            (),
        )
        is None
    )


def test_empty_reference(scene):
    image, _ = scene

    assert (
        retained_pig_count(
            image,
            image.copy(),
            (),
            (),
        )
        is None
    )
