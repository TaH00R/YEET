import numpy as np

from yeet.control.spatial_inventory import (
    InventoryFrame,
    retain_loaded_reference,
)
from yeet.world.geometry import BoundingBox


def setup_case():
    loaded = BoundingBox(50, 35, 20, 20)
    sling = BoundingBox(45, 50, 30, 70)
    waiting = BoundingBox(90, 110, 20, 20)

    image = np.zeros(
        (160, 200, 3),
        dtype=np.uint8,
    )

    image[35:55, 50:70] = (
        20,
        30,
        220,
    )

    reference = InventoryFrame(
        (waiting,),
        loaded,
        "red",
        0,
    )

    observed = InventoryFrame(
        (waiting,),
        None,
        None,
        0,
    )

    return image, reference, observed, sling


def test_retain_unchanged_loaded_bird():
    image, reference, observed, sling = setup_case()

    result = retain_loaded_reference(
        image,
        image.copy(),
        reference,
        observed,
        sling,
        sling,
    )

    assert result.loaded_species == "red"
    assert result.loaded_box == reference.loaded_box
    assert result.queue == observed.queue


def test_removed_bird_is_not_retained():
    image, reference, observed, sling = setup_case()

    current = image.copy()
    current[35:55, 50:70] = 0

    result = retain_loaded_reference(
        image,
        current,
        reference,
        observed,
        sling,
        sling,
    )

    assert result.loaded_species is None


def test_camera_change_prevents_retention():
    image, reference, observed, sling = setup_case()

    result = retain_loaded_reference(
        image,
        image.copy(),
        reference,
        observed,
        sling,
        BoundingBox(80, 50, 30, 70),
    )

    assert result.loaded_species is None


def test_independent_species_is_never_overridden():
    image, reference, observed, sling = setup_case()

    current = InventoryFrame(
        observed.queue,
        reference.loaded_box,
        "yellow",
        0,
    )

    result = retain_loaded_reference(
        image,
        image.copy(),
        reference,
        current,
        sling,
        sling,
    )

    assert result.loaded_species == "yellow"


def test_overlapping_queue_prevents_duplicate():
    image, reference, observed, sling = setup_case()

    current = InventoryFrame(
        (*observed.queue, reference.loaded_box),
        None,
        None,
        0,
    )

    result = retain_loaded_reference(
        image,
        image.copy(),
        reference,
        current,
        sling,
        sling,
    )

    assert result.loaded_species is None
