from yeet.vision.detectors.species_router import route_species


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
