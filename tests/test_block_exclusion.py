import numpy as np
import pytest

from yeet.vision.detectors.block_decomposition import RectangleRegion
from yeet.vision.detectors.block_exclusion import (
    BlockExclusionFilter,
    ExclusionConfig,
    ExclusionKind,
    ExclusionMap,
    ExclusionPolygon,
    rectangle_polygon,
)


@pytest.fixture
def region():
    return RectangleRegion(20, 20, 40, 40)


@pytest.fixture
def detector():
    return BlockExclusionFilter()


def test_empty_exclusion_map(region, detector):
    exclusions = ExclusionMap((100, 100))

    result = detector.evaluate(region, exclusions)

    assert result.accepted
    assert result.reason is None


@pytest.mark.parametrize("kind", list(ExclusionKind))
def test_full_overlap(region, detector, kind):
    polygon = rectangle_polygon(region, kind)
    exclusions = ExclusionMap((100, 100), (polygon,))

    result = detector.evaluate(region, exclusions)

    assert not result.accepted
    assert result.reason == kind
    assert result.overlap == pytest.approx(1)


def test_no_overlap(region, detector):
    polygon = rectangle_polygon(
        RectangleRegion(70, 70, 20, 20),
        ExclusionKind.TERRAIN,
    )

    exclusions = ExclusionMap((100, 100), (polygon,))

    result = detector.evaluate(region, exclusions)

    assert result.accepted


def test_partial_overlap(region):
    polygon = rectangle_polygon(
        RectangleRegion(40, 20, 40, 40),
        ExclusionKind.TERRAIN,
    )

    exclusions = ExclusionMap((100, 100), (polygon,))

    assert exclusions.overlap(
        region,
        ExclusionKind.TERRAIN,
    ) == pytest.approx(0.5)


def test_small_overlap_accepted(region, detector):
    polygon = rectangle_polygon(
        RectangleRegion(20, 20, 5, 40),
        ExclusionKind.TERRAIN,
    )

    exclusions = ExclusionMap((100, 100), (polygon,))

    assert detector.evaluate(region, exclusions).accepted


def test_terrain_overlap_rejected(region, detector):
    polygon = rectangle_polygon(
        RectangleRegion(20, 20, 20, 40),
        ExclusionKind.TERRAIN,
    )

    exclusions = ExclusionMap((100, 100), (polygon,))

    result = detector.evaluate(region, exclusions)

    assert not result.accepted
    assert result.reason == ExclusionKind.TERRAIN


def test_duplicate_polygons(region):
    polygon = rectangle_polygon(
        region,
        ExclusionKind.TERRAIN,
    )

    exclusions = ExclusionMap(
        (100, 100),
        (polygon, polygon),
    )

    assert exclusions.overlap(
        region,
        ExclusionKind.TERRAIN,
    ) == pytest.approx(1)


def test_multiple_categories(region):
    polygons = (
        rectangle_polygon(region, ExclusionKind.TERRAIN),
        rectangle_polygon(region, ExclusionKind.BACKGROUND),
    )

    exclusions = ExclusionMap((100, 100), polygons)

    assert len(exclusions.kinds) == 2

    assert exclusions.overlap(
        region,
        ExclusionKind.TERRAIN,
    ) == pytest.approx(1)

    assert exclusions.overlap(
        region,
        ExclusionKind.BACKGROUND,
    ) == pytest.approx(1)


def test_mask_suppression(region):
    polygon = rectangle_polygon(
        region,
        ExclusionKind.TERRAIN,
    )

    exclusions = ExclusionMap((100, 100), (polygon,))

    mask = np.full((100, 100), 255, dtype=np.uint8)

    result = exclusions.suppress_mask(mask)

    assert np.count_nonzero(result) == 8400
    assert np.count_nonzero(mask) == 10000


def test_mask_copy(region):
    polygon = rectangle_polygon(
        region,
        ExclusionKind.TERRAIN,
    )

    exclusions = ExclusionMap((100, 100), (polygon,))

    mask = exclusions.mask(ExclusionKind.TERRAIN)
    mask.fill(0)

    assert np.count_nonzero(exclusions.mask(ExclusionKind.TERRAIN)) == 1600


def test_batch_filter(region, detector):
    polygon = rectangle_polygon(
        region,
        ExclusionKind.SLINGSHOT,
    )

    exclusions = ExclusionMap((100, 100), (polygon,))

    second = RectangleRegion(70, 70, 20, 20)

    result = detector.apply(
        (region, second),
        exclusions,
    )

    assert result.accepted == (second,)
    assert len(result.rejected) == 1


@pytest.mark.parametrize("seed", range(20))
def test_integral_equivalence(seed):
    rng = np.random.default_rng(seed)

    polygons = []

    for _ in range(10):
        x = rng.integers(0, 80)
        y = rng.integers(0, 80)

        polygons.append(
            rectangle_polygon(
                RectangleRegion(x, y, 20, 20),
                ExclusionKind.TERRAIN,
            )
        )

    exclusions = ExclusionMap(
        (100, 100),
        tuple(polygons),
    )

    mask = exclusions.mask(ExclusionKind.TERRAIN)

    for _ in range(20):
        x = rng.integers(0, 90)
        y = rng.integers(0, 90)

        region = RectangleRegion(x, y, 10, 10)

        expected = np.count_nonzero(mask[y : y + 10, x : x + 10]) / region.area

        actual = exclusions.overlap(
            region,
            ExclusionKind.TERRAIN,
        )

        assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "region",
    [
        RectangleRegion(-1, 0, 10, 10),
        RectangleRegion(0, -1, 10, 10),
        RectangleRegion(0, 0, 0, 10),
        RectangleRegion(90, 90, 20, 20),
    ],
)
def test_invalid_region(region):
    exclusions = ExclusionMap((100, 100))

    with pytest.raises(ValueError):
        exclusions.overlap(
            region,
            ExclusionKind.TERRAIN,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"terrain_overlap": 0},
        {"terrain_overlap": 1.1},
        {"entity_overlap": -1},
        {"background_overlap": 2},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ExclusionConfig(**kwargs)


def test_invalid_polygon():
    with pytest.raises(ValueError):
        ExclusionPolygon(
            ExclusionKind.TERRAIN,
            ((0, 0), (10, 10)),
        )
