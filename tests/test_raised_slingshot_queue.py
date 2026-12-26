from types import SimpleNamespace

import pytest

from yeet.vision.routed_recovery import supported_inventory_bird
from yeet.world.entities import BirdStatus
from yeet.world.geometry import BoundingBox, Point

SLING = SimpleNamespace(bbox=BoundingBox(430, 655, 36, 80), anchor=Point(449, 665))


@pytest.mark.parametrize(
    ("height", "expected"), [(1.0, True), (2.0, True), (2.6, True), (3.5, False)]
)
def test_birds_may_wait_far_below_a_raised_slingshot(height, expected):
    bird = SimpleNamespace(
        center=Point(360, 665 + 80 * height),
        is_loaded=False,
        status=BirdStatus.WAITING,
    )

    assert supported_inventory_bird(bird, SLING) is expected
