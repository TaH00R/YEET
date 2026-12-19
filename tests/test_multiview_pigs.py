from unittest.mock import Mock

import numpy as np
import pytest

from yeet.control.camera_inspection import (
    CameraInspectionResult,
    CameraObservation,
)
from yeet.vision.camera_registration import CameraTransform
from yeet.vision.detectors.entity_verification import VerifiedEntity
from yeet.vision.multiview_pigs import (
    MultiViewPigConfig,
    MultiViewPigFusion,
    project_pig,
    same_pig,
)


def pig(
    bbox=(100, 100, 20, 20),
    score=0.90,
    kind="pig",
):
    return VerifiedEntity(
        kind=kind,
        bbox=bbox,
        score=score,
        margin=0.10,
        sprite_name="PIGLETTE_SMALL_01",
        original_kind=kind,
        original_bbox=bbox,
        context="pig",
    )


def transform(
    scale=2.0,
    x=0.0,
    y=0.0,
    error=0.5,
):
    return CameraTransform(
        scale=scale,
        translation_x=x,
        translation_y=y,
        inliers=100,
        inlier_ratio=0.90,
        median_error=error,
    )


def inspection(
    transforms=None,
    restored=True,
):
    frame = np.zeros(
        (500, 800, 3),
        dtype=np.uint8,
    )

    if transforms is None:
        transforms = (transform(),)

    return CameraInspectionResult(
        overview=frame,
        observations=tuple(
            CameraObservation(
                frame=frame,
                transform=value,
                elapsed_ms=10,
            )
            for value in transforms
        ),
        restored_frame=frame,
        restoration_transform=transform(1),
        restored=restored,
        elapsed_ms=100,
    )


def test_project_zoomed_pig():
    result = project_pig(
        pig((200, 200, 40, 40)),
        transform(),
        800,
        500,
    )

    assert result is not None
    assert result.bbox == (100, 100, 20, 20)


def test_project_translated_pig():
    result = project_pig(
        pig((250, 180, 40, 40)),
        transform(x=50, y=-20),
        800,
        500,
    )

    assert result is not None
    assert result.bbox == (100, 100, 20, 20)


def test_outside_frame_rejected():
    assert (
        project_pig(
            pig((10, 10, 20, 20)),
            transform(x=100),
            800,
            500,
        )
        is None
    )


def test_identical_pigs():
    assert same_pig(
        pig(),
        pig(),
        MultiViewPigConfig(),
    )


def test_separate_pigs():
    assert not same_pig(
        pig(),
        pig((150, 100, 20, 20)),
        MultiViewPigConfig(),
    )


def test_recover_missing_pig():
    result = MultiViewPigFusion().fuse(
        (pig(),),
        inspection(),
        lambda _: (pig((300, 200, 40, 40)),),
    )

    assert result.count == 2
    assert result.recovered_count == 1
    assert result.usable


def test_duplicate_not_added():
    result = MultiViewPigFusion().fuse(
        (pig(),),
        inspection(),
        lambda _: (pig((200, 200, 40, 40)),),
    )

    assert result.count == 1
    assert result.duplicate_count == 1


def test_multiple_views_deduplicated():
    result = MultiViewPigFusion().fuse(
        (),
        inspection((transform(), transform())),
        lambda _: (pig((200, 200, 40, 40)),),
    )

    assert result.count == 1
    assert result.recovered_count == 1
    assert result.duplicate_count == 1
    assert result.views_processed == 2


def test_failed_restoration_blocks_fusion():
    detector = Mock()

    result = MultiViewPigFusion().fuse(
        (pig(),),
        inspection(restored=False),
        detector,
    )

    assert not result.usable
    assert result.count == 1

    detector.assert_not_called()


def test_low_confidence_rejected():
    result = MultiViewPigFusion().fuse(
        (),
        inspection(),
        lambda _: (pig(score=0.50),),
    )

    assert result.count == 0
    assert result.rejected_count == 1


def test_non_pig_rejected():
    result = MultiViewPigFusion().fuse(
        (),
        inspection(),
        lambda _: (pig(kind="red"),),
    )

    assert result.count == 0


def test_bad_registration_skipped():
    detector = Mock()

    result = MultiViewPigFusion().fuse(
        (),
        inspection((transform(error=10),)),
        detector,
    )

    assert result.views_processed == 0

    detector.assert_not_called()


def test_insufficient_zoom_skipped():
    result = MultiViewPigFusion().fuse(
        (),
        inspection((transform(scale=1.01),)),
        lambda _: (pig(),),
    )

    assert result.count == 0
    assert result.views_processed == 0


@pytest.mark.parametrize(
    "score",
    [-1, 2, float("nan")],
)
def test_invalid_configuration(score):
    with pytest.raises(ValueError):
        MultiViewPigConfig(min_score=score)
