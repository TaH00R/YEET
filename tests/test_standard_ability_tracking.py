import cv2
import numpy as np
import pytest

from yeet.control.chuck_tracking import locate_ability
from yeet.world.abilities import BirdAbility
from yeet.world.geometry import Point


@pytest.mark.parametrize(
    ("ability", "hsv"),
    [
        (BirdAbility.ACCELERATE, (28, 220, 230)),
        (BirdAbility.SPLIT, (105, 110, 180)),
        (BirdAbility.EXPLODE, (0, 0, 35)),
        (BirdAbility.EGG_DROP, (0, 0, 230)),
        (BirdAbility.BOOMERANG, (60, 180, 200)),
        (BirdAbility.INFLATE, (16, 220, 220)),
        (BirdAbility.BUBBLE_LIFT, (155, 160, 220)),
    ],
)
def test_standard_projectile_tracking(ability, hsv):
    reference = np.full(
        (200, 300, 3),
        128,
        dtype=np.uint8,
    )

    image = reference.copy()

    pixel = np.array([[hsv]], dtype=np.uint8)

    color = tuple(
        int(value)
        for value in cv2.cvtColor(
            pixel,
            cv2.COLOR_HSV2BGR,
        )[0, 0]
    )

    cv2.circle(image, (150, 100), 8, color, -1)

    point = Point(150, 100)

    found = locate_ability(
        reference,
        image,
        point,
        ability,
    )

    assert found is not None
    assert found.distance_to(point) < 2

    assert (
        locate_ability(
            image,
            image,
            point,
            ability,
        )
        is None
    )


def test_unsupported_ability():
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    assert (
        locate_ability(
            image,
            image,
            Point(150, 100),
            BirdAbility.UNKNOWN,
        )
        is None
    )
