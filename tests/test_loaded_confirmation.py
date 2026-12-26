from unittest.mock import Mock

import numpy as np
import pytest

from yeet.control.spatial_inventory import InventoryFrame, confirm_loaded_reference
from yeet.world.geometry import BoundingBox

BOX = BoundingBox(20, 20, 30, 30)
REFERENCE = InventoryFrame((), BOX, "matilda", 0)
IDLE = np.full((80, 80, 3), 200, dtype=np.uint8)


def animated():
    image = IDLE.copy()
    image[25:45, 25:45] = 40

    return image


def confirm(initial, captures, observed=None):
    observe = Mock(return_value=observed)
    capture = Mock(side_effect=captures)

    return (
        confirm_loaded_reference(
            IDLE,
            initial,
            REFERENCE,
            capture,
            observe,
            attempts=3,
            interval=0,
        ),
        capture,
        observe,
    )


def test_matching_appearance_needs_no_recheck():
    result, capture, observe = confirm(IDLE, [])

    assert result is IDLE
    capture.assert_not_called()
    observe.assert_not_called()


def test_transient_animation_recovers():
    result, _, observe = confirm(animated(), [animated(), IDLE])

    assert result is IDLE
    observe.assert_not_called()


def test_persistent_animation_requires_same_bird():
    observed = InventoryFrame((), BoundingBox(21, 20, 30, 31), "matilda", 0)
    result, _, observe = confirm(animated(), [animated()] * 3, observed)

    assert result is not None
    observe.assert_called_once()


@pytest.mark.parametrize(
    "observed",
    [
        InventoryFrame((), None, None, 0),
        InventoryFrame((), BOX, "red", 0),
        InventoryFrame((), BoundingBox(60, 20, 30, 30), "matilda", 0),
    ],
)
def test_unconfirmed_bird_still_blocks_launch(observed):
    assert confirm(animated(), [animated()] * 3, observed)[0] is None


def test_capture_failure_propagates():
    with pytest.raises(RuntimeError):
        confirm(animated(), RuntimeError("focus lost"))


def test_invalid_budget():
    with pytest.raises(ValueError):
        confirm_loaded_reference(IDLE, IDLE, REFERENCE, Mock(), Mock(), attempts=0)
