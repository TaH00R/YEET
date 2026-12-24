from yeet.vision.detectors.inventory_reconciliation import (
    reconcile_inventory,
)


def entity(kind):
    return {
        "kind": kind,
        "bbox": [10, 20, 30, 40],
        "score": 0.9,
    }


def reconcile(entities, birds, pigs):
    return reconcile_inventory(
        entities,
        birds,
        pigs,
        identity_verified=True,
        initial_frame=True,
    )


def test_exact_inventory():
    result = reconcile(
        [entity("red"), entity("pig")],
        {"red": 1},
        1,
    )

    assert result["inventory_consistent"] is True


def test_unexpected_species_quarantined():
    result = reconcile(
        [
            entity("red"),
            entity("orange"),
            entity("pig"),
        ],
        {"red": 1},
        1,
    )

    assert len(result["entities"]) == 2
    assert result["quarantined"][0]["kind"] == "orange"


def test_missing_birds_are_reported():
    result = reconcile(
        [entity("blue")],
        {"blue": 3},
        0,
    )

    assert result["missing_birds"] == {"blue": 2}
    assert result["inventory_consistent"] is False


def test_surplus_birds_are_preserved():
    result = reconcile(
        [entity("red"), entity("red")],
        {"red": 1},
        0,
    )

    assert result["surplus_birds"] == {"red": 1}
    assert len(result["entities"]) == 2


def test_missing_pigs_are_not_created():
    result = reconcile(
        [entity("pig")],
        {},
        3,
    )

    assert result["missing_pigs"] == 2
    assert len(result["entities"]) == 1


def test_unverified_identity_disables_metadata():
    result = reconcile_inventory(
        [entity("orange")],
        {"red": 1},
        0,
        initial_frame=True,
    )

    assert result["inventory_consistent"] is None
    assert len(result["entities"]) == 1
    assert not result["quarantined"]


def test_metadata_disabled_after_shot():
    result = reconcile_inventory(
        [entity("blue")],
        {"red": 3},
        5,
        identity_verified=True,
        initial_frame=False,
    )

    assert not result["metadata_active"]
    assert result["missing_pigs"] is None
    assert len(result["entities"]) == 1
