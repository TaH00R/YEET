from types import SimpleNamespace

import pytest

from yeet.vision.detectors.pig_search_regions import (
    PigSearchRegionConfig,
    build_pig_search_regions,
    region_iou,
)


def candidate(
    bbox=(40, 40, 20, 20),
    score=0.90,
    kind="pig",
):
    return SimpleNamespace(
        kind=kind,
        bbox=bbox,
        score=score,
        area=bbox[2] * bbox[3],
    )


def test_identical_region_iou():
    box = (10, 10, 20, 20)

    assert region_iou(box, box) == 1.0


def test_disjoint_region_iou():
    assert (
        region_iou(
            (0, 0, 10, 10),
            (20, 20, 10, 10),
        )
        == 0.0
    )


def test_empty_candidates():
    assert (
        build_pig_search_regions(
            (),
            100,
            100,
        )
        == ()
    )


def test_region_padding():
    result = build_pig_search_regions(
        (candidate(),),
        100,
        100,
    )

    assert result == ((25, 25, 50, 50),)


def test_region_clipped_to_frame():
    result = build_pig_search_regions(
        (candidate(bbox=(0, 0, 20, 20)),),
        100,
        100,
    )

    assert result == ((0, 0, 35, 35),)


def test_small_fragment_rejected():
    result = build_pig_search_regions(
        (candidate(bbox=(10, 10, 5, 5)),),
        100,
        100,
    )

    assert result == ()


def test_large_component_rejected():
    result = build_pig_search_regions(
        (candidate(bbox=(10, 10, 200, 200)),),
        500,
        500,
    )

    assert result == ()


def test_low_score_rejected():
    result = build_pig_search_regions(
        (candidate(score=0.20),),
        100,
        100,
    )

    assert result == ()


def test_non_pig_rejected():
    result = build_pig_search_regions(
        (candidate(kind="red"),),
        100,
        100,
    )

    assert result == ()


def test_duplicate_regions_suppressed():
    result = build_pig_search_regions(
        (
            candidate(),
            candidate(
                bbox=(41, 41, 20, 20),
                score=0.80,
            ),
        ),
        100,
        100,
    )

    assert len(result) == 1


def test_separate_regions_preserved():
    result = build_pig_search_regions(
        (
            candidate(bbox=(20, 20, 20, 20)),
            candidate(bbox=(200, 20, 20, 20)),
        ),
        300,
        100,
    )

    assert len(result) == 2


def test_region_budget():
    candidates = tuple(
        candidate(
            bbox=(index * 100, 40, 20, 20),
        )
        for index in range(10)
    )

    result = build_pig_search_regions(
        candidates,
        1200,
        100,
        PigSearchRegionConfig(max_regions=3),
    )

    assert len(result) == 3


def test_invalid_frame():
    with pytest.raises(ValueError):
        build_pig_search_regions(
            (),
            0,
            100,
        )


def test_invalid_configuration():
    with pytest.raises(ValueError):
        PigSearchRegionConfig(max_regions=0)


def test_nonfinite_score():
    result = build_pig_search_regions(
        (candidate(score=float("nan")),),
        100,
        100,
    )

    assert result == ()
