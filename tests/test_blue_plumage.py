from types import SimpleNamespace

import numpy as np

from yeet.vision.detectors.species_router import discard_colourless_blues
from yeet.vision.loaded_roi import recover_loaded_roi
from yeet.world.geometry import BoundingBox, Point

BLUE = (200, 150, 70)
WOOD = (45, 80, 140)

SLING = SimpleNamespace(bbox=BoundingBox(200, 0, 20, 50), anchor=Point(210.0, 10.0))


def entity(kind, x):
    return {"kind": kind, "score": 0.4, "bbox": [x, 20, 14, 14]}


def test_blue_bird_needs_some_blue_colour():
    image = np.full((60, 120, 3), WOOD, dtype=np.uint8)
    image[24:30, 24:30] = BLUE
    real, wood = entity("blue", 20), entity("blue", 60)

    assert discard_colourless_blues(image, [real, wood], SLING) == [real]


def test_other_species_are_untouched():
    image = np.full((60, 120, 3), WOOD, dtype=np.uint8)
    others = [entity("red", 20), entity("pig", 60)]

    assert discard_colourless_blues(image, others, SLING) == others


def test_loaded_bird_is_kept_even_when_its_box_shows_no_blue():
    image = np.full((60, 260, 3), WOOD, dtype=np.uint8)
    loaded = {"kind": "blue", "score": 0.4, "bbox": [208, 8, 14, 14]}

    assert discard_colourless_blues(image, [loaded], SLING) == [loaded]


def test_loaded_box_showing_blue_replaces_a_misplaced_one():
    image = np.full((60, 260, 3), WOOD, dtype=np.uint8)
    image[4:14, 200:206] = BLUE
    visible = {"kind": "blue", "score": 0.35, "bbox": [198, 2, 14, 14]}
    misplaced = {"kind": "blue", "score": 0.36, "bbox": [214, 2, 14, 14]}

    assert discard_colourless_blues(image, [misplaced, visible], SLING) == [visible]


def test_misplaced_loaded_box_moves_onto_the_feathers():
    image = np.full((60, 260, 3), WOOD, dtype=np.uint8)
    image[4:14, 200:206] = BLUE
    misplaced = {"kind": "blue", "score": 0.36, "bbox": [210, 2, 14, 14]}

    (loaded,) = discard_colourless_blues(image, [misplaced], SLING)
    x, y, width, height = loaded["bbox"]

    assert abs(x + width / 2 - 202.5) <= 1
    assert abs(y + height / 2 - 8.5) <= 1
    assert (width, height) == (14, 14)


def recover_pocket(colour, entities=()):
    image = np.full((400, 400, 3), WOOD, dtype=np.uint8)
    image[194:206, 194:206] = colour
    sling = SimpleNamespace(
        bbox=BoundingBox(180, 190, 40, 100),
        anchor=Point(200.0, 200.0),
        score=0.95,
        reused=False,
    )

    return recover_loaded_roi(image, sling, entities, lambda _: {"entities": []})


def test_loaded_blue_bird_is_recognised_by_its_feathers():
    loaded = recover_pocket(BLUE)
    x, y, width, height = loaded["bbox"]

    assert loaded["kind"] == "blue"
    assert abs(x + width / 2 - 199.5) <= 1
    assert abs(y + height / 2 - 199.5) <= 1


def test_empty_pocket_and_other_birds_are_not_turned_blue():
    assert recover_pocket(WOOD) is None
    assert recover_pocket((40, 200, 230)) is None


def test_known_loaded_bird_is_not_replaced():
    red = {"kind": "red", "score": 0.8, "bbox": [190, 190, 20, 20]}

    assert recover_pocket(BLUE, [red]) is None
