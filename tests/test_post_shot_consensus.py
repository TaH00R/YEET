from yeet.control.post_shot_consensus import (
    InventoryObservation,
    resolve_inventory,
)


def test_stable_inventory():
    sample = InventoryObservation(3, 8, "red")

    result = resolve_inventory((sample,) * 4)

    assert result.stable
    assert result.observation == sample
    assert result.confidence == 1.0


def test_one_noisy_frame():
    correct = InventoryObservation(3, 8, "red")
    noisy = InventoryObservation(2, 8, None)

    result = resolve_inventory(
        (correct, noisy, correct, correct),
    )

    assert result.stable
    assert result.observation == correct
    assert result.confidence == 0.75


def test_species_disagreement():
    red = InventoryObservation(3, 8, "red")
    orange = InventoryObservation(3, 8, "bubbles")

    result = resolve_inventory(
        (red, orange, red, orange),
    )

    assert not result.stable


def test_insufficient_observations():
    sample = InventoryObservation(3, 8, "red")

    assert not resolve_inventory((sample, sample)).stable


def test_empty_observations():
    result = resolve_inventory(())

    assert not result.stable
    assert result.samples == 0
