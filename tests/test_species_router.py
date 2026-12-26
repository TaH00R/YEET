import numpy as np

from yeet.vision.detectors.species_router import (
    buried_entities,
    recover_damaged_pigs,
    route_species,
)


def entity(kind):
    return {
        "kind": kind,
        "bbox": [10, 20, 30, 40],
        "score": 0.9,
    }


def test_learned_birds_are_preserved():
    result = route_species(
        [entity("blue"), entity("red")],
        [],
    )

    assert len(result) == 2
    assert all(row["perception_source"] == "learned" for row in result)


def test_hybrid_pigs_are_preserved():
    result = route_species(
        [],
        [entity("pig")],
    )

    assert len(result) == 1
    assert result[0]["perception_source"] == "hybrid"


def test_pig_duplicates_are_not_introduced():
    result = route_species(
        [entity("pig")],
        [entity("pig")],
    )

    assert len(result) == 1


def test_hybrid_birds_are_not_selected():
    result = route_species(
        [entity("blue")],
        [entity("black")],
    )

    assert [row["kind"] for row in result] == ["blue"]


def test_empty_inputs():
    assert route_species([], []) == []


def test_input_is_not_modified():
    original = entity("red")

    route_species([original], [])

    assert "perception_source" not in original


SKIN = (74, 214, 95)


def pig(x, y, size=46, score=0.35, kind="pig"):
    return {"kind": kind, "score": score, "bbox": [x, y, size, size]}


def painted(*boxes):
    image = np.full((400, 800, 3), (230, 200, 160), dtype=np.uint8)

    for x, y, size in boxes:
        image[y : y + size, x : x + size] = SKIN

    return image


def test_damaged_pig_is_recovered():
    known = pig(600, 200, score=0.9)
    damaged = pig(300, 200)

    result = recover_damaged_pigs(painted((300, 200, 46)), [damaged], [known])

    assert [item["bbox"] for item in result] == [known["bbox"], damaged["bbox"]]


def test_pig_without_skin_is_not_recovered():
    known = pig(600, 200, score=0.9)

    assert recover_damaged_pigs(painted(), [pig(300, 200)], [known]) == [known]


def test_covered_small_and_weak_pigs_are_not_recovered():
    known = pig(600, 200, score=0.9)
    image = painted((590, 190, 60), (300, 200, 20), (100, 200, 46))
    learned = [pig(610, 210, 30), pig(300, 200, 20), pig(100, 200, score=0.2)]

    assert recover_damaged_pigs(image, learned, [known]) == [known]


def test_learned_pig_needs_a_confirmed_scale():
    assert recover_damaged_pigs(painted((300, 200, 46)), [pig(300, 200)], []) == []


def test_recorded_bird_inside_the_soil_is_buried():
    terrain = np.zeros((1053, 1840), np.uint8)
    terrain[843:] = 1

    phantom = {"kind": "blue", "bbox": [329, 859, 24, 23], "score": 0.4}
    waiting = {"kind": "red", "bbox": [356, 819, 21, 26], "score": 0.6}

    assert buried_entities([phantom, waiting], terrain) == [phantom]
    assert buried_entities([phantom], None) == []
