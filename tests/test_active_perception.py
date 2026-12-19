from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from yeet.control.active_perception import ActivePerception


@pytest.fixture
def frame():
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


@pytest.fixture
def controller(frame):
    inspector = Mock()

    inspector.inspect.return_value = SimpleNamespace(
        overview=frame,
        restored_frame=frame,
        restored=True,
        elapsed_ms=100.0,
    )

    inspector.registrar.register.return_value.is_identity.return_value = True

    perception = Mock()
    fusion = Mock()

    fusion.fuse.return_value = SimpleNamespace(
        pigs=(),
        recovered_count=2,
        duplicate_count=1,
        rejected_count=0,
        views_processed=1,
        count=2,
        restored=True,
    )

    return ActivePerception(
        inspector,
        perception,
        fusion=fusion,
    )


def test_disabled_by_default(controller, frame):
    assert controller.inspect(frame, ()) == ()
    controller.inspector.inspect.assert_not_called()


def test_missing_pigs_trigger_inspection(controller, frame):
    controller.begin_turn()
    controller.inspect(frame, ())

    controller.inspector.inspect.assert_called_once()

    assert controller.stats.inspections == 1
    assert controller.stats.recovered == 2
    assert controller.stats.duplicates == 1
    assert controller.stats.views == 1


def test_inspection_budget(controller, frame):
    controller.begin_turn()

    for _ in range(5):
        controller.inspect(frame, ())

    assert controller.stats.inspections == 2
    assert controller.inspector.inspect.call_count == 2


def test_turn_resets_budget(controller, frame):
    controller.begin_turn()
    controller.inspect(frame, ())

    controller.begin_turn()

    assert controller.stats.inspections == 0
    assert controller.stats.recovered == 0


def test_restoration_failure(controller, frame):
    controller.begin_turn()
    controller.inspector.inspect.return_value.restored = False

    with pytest.raises(RuntimeError, match="restore camera"):
        controller.inspect(frame, ())

    assert not controller.enabled
    controller.fusion.fuse.assert_not_called()


def test_changed_overview_rejected(controller, frame):
    controller.begin_turn()

    transform = controller.inspector.registrar.register.return_value
    transform.is_identity.return_value = False

    with pytest.raises(RuntimeError, match="Overview changed"):
        controller.inspect(frame, ())

    controller.fusion.fuse.assert_not_called()


def test_confident_pigs_skip_inspection(controller, frame):
    controller.begin_turn()

    pigs = (
        SimpleNamespace(
            score=0.98,
            bbox=(100, 100, 40, 40),
        ),
    )

    assert controller.inspect(frame, pigs) == pigs
    assert controller.stats.skipped == 1

    controller.inspector.inspect.assert_not_called()


def test_end_turn_disables_inspection(controller, frame):
    controller.begin_turn()
    controller.end_turn()
    controller.inspect(frame, ())

    controller.inspector.inspect.assert_not_called()
