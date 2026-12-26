import cv2
import numpy as np
import pytest

from yeet.control.chuck_tracking import (
    locate_blues,
    locate_chuck,
)
from yeet.world.geometry import Point


@pytest.mark.parametrize(
    ("locator", "color"),
    [
        (locate_chuck, (0, 255, 255)),
        (locate_blues, (255, 180, 0)),
    ],
)
def test_moving_projectile(locator, color):
    reference = np.zeros((200, 300, 3), dtype=np.uint8)
    image = reference.copy()

    cv2.circle(image, (150, 100), 8, color, -1)

    found = locator(reference, image, Point(150, 100))

    assert found is not None
    assert found.distance_to(Point(150, 100)) < 2


def test_static_blue_object():
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    cv2.circle(image, (150, 100), 8, (255, 180, 0), -1)

    assert locate_blues(image, image, Point(150, 100)) is None


def test_wrong_species():
    reference = np.zeros((200, 300, 3), dtype=np.uint8)
    image = reference.copy()

    cv2.circle(image, (150, 100), 8, (0, 255, 255), -1)

    assert locate_blues(reference, image, Point(150, 100)) is None


def test_ambiguous_blue_candidates():
    reference = np.zeros((200, 300, 3), dtype=np.uint8)
    image = reference.copy()

    cv2.circle(image, (136, 100), 6, (255, 180, 0), -1)
    cv2.circle(image, (164, 100), 6, (255, 180, 0), -1)

    assert locate_blues(reference, image, Point(150, 100)) is None
