from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from yeet.physics.collision import CollisionScene
from yeet.physics.projectile import Projectile
from yeet.vision.hills import hill_boxes, hill_mask
from yeet.world.geometry import BoundingBox, Point

SKY = (225, 215, 200)
SOIL = (20, 32, 51)
WOOD = (40, 130, 215)

SLINGSHOT = SimpleNamespace(
    bbox=BoundingBox(100, 300, 40, 90),
    anchor=Point(120.0, 300.0),
)


def picture():
    return np.full((500, 900, 3), SKY, dtype=np.uint8)


def with_hill():
    image = picture()
    outline = np.array([[400, 400], [450, 200], [550, 200], [600, 400]])
    cv2.fillPoly(image, [outline], SOIL)

    return image


def test_solid_soil_is_found():
    mask = hill_mask(with_hill())

    assert mask[300, 500]
    assert not mask[300, 300]
    assert mask.sum() == pytest.approx(30000, rel=0.05)


def test_wooden_blocks_are_not_terrain():
    image = picture()
    cv2.rectangle(image, (400, 200), (500, 400), WOOD, -1)
    cv2.rectangle(image, (400, 200), (500, 400), SOIL, 3)

    assert not hill_mask(image).any()
    assert hill_boxes(hill_mask(image), SLINGSHOT, 1.0, 10) == ()


def test_hill_blocks_a_flat_shot_but_not_one_above_it():
    boxes = hill_boxes(hill_mask(with_hill()), SLINGSHOT, 1.0, 10)
    scene = CollisionScene(boxes, 10)

    flat = Projectile(Point(0, 0), Point(500, 60), 50)
    above = Projectile(Point(0, 200), Point(500, 60), 50)

    collision = scene.first_collision(flat, 1.2)

    assert int(collision.obstacle.identifier) < 0
    assert 280 <= collision.position.x <= 340
    assert scene.first_collision(above, 1.2) is None


def test_object_resting_on_a_hill_stays_reachable():
    boxes = hill_boxes(hill_mask(with_hill()), SLINGSHOT, 1.0, 10)
    scene = CollisionScene(boxes, 10)
    landing = Projectile(Point(380, 200), Point(0, -100), 50)

    assert scene.first_collision(landing, 2.0).position.y == pytest.approx(100, abs=3)


def test_terrain_scales_with_the_camera():
    single = hill_boxes(hill_mask(with_hill()), SLINGSHOT, 1.0, 0)
    double = hill_boxes(hill_mask(with_hill()), SLINGSHOT, 2.0, 0)

    assert max(box.maximum.y for box in double) == pytest.approx(
        max(box.maximum.y for box in single) / 2
    )
