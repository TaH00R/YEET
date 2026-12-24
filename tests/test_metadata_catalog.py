import pytest

from yeet.vision.detectors.metadata_catalog import (
    MetadataCatalog,
    reconcile_level,
)


def record(
    level,
    birds=None,
    unknown=None,
    episode="test_episode",
):
    return {
        "episode": episode,
        "level": level,
        "birds": birds if birds is not None else {"red": 3},
        "pigs": {"small": 2},
        "abilities": {},
        "unknown_bird_definitions": unknown or {},
    }


def entity(kind):
    return {
        "kind": kind,
        "bbox": [10, 20, 30, 40],
        "score": 0.9,
    }


def test_exact_lookup():
    catalog = MetadataCatalog([record("Level1")])

    result = catalog.get("test_episode", "Level1")

    assert result.birds == {"red": 3}
    assert result.pigs == 2


def test_duplicate_identity_rejected():
    with pytest.raises(ValueError):
        MetadataCatalog([record("Level1"), record("Level1")])


def test_ranking():
    catalog = MetadataCatalog(
        [
            record("Level1", {"red": 3}),
            record("Level2", {"blue": 3}),
        ]
    )

    entities = [
        entity("blue"),
        entity("blue"),
        entity("blue"),
        entity("pig"),
        entity("pig"),
    ]

    distance, inventory = catalog.rank(entities)[0]

    assert distance == 0
    assert inventory.level == "Level2"


def test_ambiguous_matches_preserved():
    catalog = MetadataCatalog([record("Level1"), record("Level2")])

    ranked = catalog.rank(
        [
            entity("red"),
            entity("red"),
            entity("red"),
            entity("pig"),
            entity("pig"),
        ]
    )

    assert ranked[0][0] == ranked[1][0] == 0


def test_unknown_birds_disable_reconciliation():
    catalog = MetadataCatalog(
        [
            record(
                "Level1",
                unknown={"UnknownBird": 1},
            )
        ]
    )

    inventory = catalog.get("test_episode", "Level1")

    result = reconcile_level(
        [entity("orange")],
        inventory,
        identity_verified=True,
        initial_frame=True,
    )

    assert not result["metadata_active"]
    assert not result["quarantined"]


def test_verified_inventory_reconciliation():
    catalog = MetadataCatalog([record("Level1")])

    inventory = catalog.get("test_episode", "Level1")

    result = reconcile_level(
        [entity("orange")],
        inventory,
        identity_verified=True,
        initial_frame=True,
    )

    assert result["metadata_active"]
    assert len(result["quarantined"]) == 1
