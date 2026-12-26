import cv2
import numpy as np
import pytest

from yeet.vision.detectors.species_router import recover_damaged_pigs
from yeet.vision.turned_pigs import TURNS, find_turned_pigs, search_region, turn
from yeet.world.geometry import BoundingBox

SLING = BoundingBox(100, 300, 40, 90)
SKIN = (60, 210, 110)
CENTER = (500, 330)


def picture():
    image = np.full((500, 900, 3), (225, 215, 200), dtype=np.uint8)
    cv2.circle(image, CENTER, 18, SKIN, -1)

    return image


class Detector:
    """Reports the green disc in the first `views` pictures it is shown."""

    def __init__(self, views, kind="pig"):
        self.views = views
        self.kind = kind
        self.calls = 0

    def __call__(self, image):
        self.calls += 1

        if self.calls > self.views:
            return {"entities": []}

        mask = cv2.inRange(image, (40, 190, 90), (80, 230, 130))
        x, y, width, height = cv2.boundingRect(mask)

        return {
            "entities": [
                {"kind": self.kind, "score": 0.4, "bbox": [x, y, width, height]}
            ]
        }


def test_pig_agreed_by_enough_views_is_placed_in_the_picture():
    pigs = find_turned_pigs(Detector(len(TURNS)), picture(), SLING)

    assert len(pigs) == 1

    x, y, width, height = pigs[0]["bbox"]

    assert x + width / 2 == pytest.approx(CENTER[0], abs=2)
    assert y + height / 2 == pytest.approx(CENTER[1], abs=2)
    assert width == pytest.approx(37, abs=3)


@pytest.mark.parametrize(("views", "expected"), [(3, 0), (4, 1)])
def test_a_few_agreeing_views_are_not_enough(views, expected):
    assert len(find_turned_pigs(Detector(views), picture(), SLING)) == expected


def test_birds_are_not_reported_as_pigs():
    assert find_turned_pigs(Detector(len(TURNS), "red"), picture(), SLING) == []


def test_detections_without_pig_skin_are_rejected():
    def predict(image):
        height, width = image.shape[:2]
        box = [width / 2 - 15, height / 2 - 15, 30, 30]

        return {"entities": [{"kind": "pig", "score": 0.9, "bbox": box}]}

    blank = np.full((500, 900, 3), (225, 215, 200), dtype=np.uint8)

    assert find_turned_pigs(predict, blank, SLING) == []


def test_search_starts_beyond_the_slingshot():
    left, top, right, bottom = search_region(picture(), SLING)

    assert left > SLING.right
    assert 0 <= top < bottom <= 500
    assert right == 900


def test_turning_can_be_undone():
    turned, inverse = turn(picture(), 45)
    mask = cv2.inRange(turned, (40, 190, 90), (80, 230, 130))
    x, y, width, height = cv2.boundingRect(mask)
    restored = inverse @ np.array([x + width / 2, y + height / 2, 1.0])

    assert restored == pytest.approx(CENTER, abs=2)


@pytest.mark.parametrize(("offset", "expected"), [(30, 2), (10, 1)])
def test_touching_pigs_are_kept_but_duplicates_are_not(offset, expected):
    image = np.full((300, 300, 3), SKIN, dtype=np.uint8)
    known = {"kind": "pig", "score": 0.9, "bbox": [100, 100, 40, 40]}
    other = {"kind": "pig", "score": 0.8, "bbox": [100, 100 + offset, 40, 40]}

    assert len(recover_damaged_pigs(image, [other], [known])) == expected
