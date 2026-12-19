import pytest

from yeet.vision.detectors.sprite_search_bands import (
    SearchWindow,
    clip_tiles,
    group_windows,
    view_search_sizes,
)


def test_overlapping_windows_share_band():
    first = SearchWindow(0, (0, 10, 100, 110), (0, 0, 200, 240))
    second = SearchWindow(1, (60, 10, 160, 110), (120, 0, 320, 240))
    bands = group_windows((second, first))
    assert len(bands) == 1
    assert bands[0].bounds == (0, 10, 160, 110)
    assert bands[0].windows == (first, second)


def test_separate_rows_do_not_merge():
    first = SearchWindow(0, (0, 0, 100, 100), (0, 0, 200, 200))
    second = SearchWindow(1, (0, 50, 100, 150), (0, 100, 200, 300))
    assert len(group_windows((first, second))) == 2


def test_sparse_regions_do_not_expand_search():
    first = SearchWindow(0, (0, 0, 100, 20), (0, 0, 200, 200))
    second = SearchWindow(1, (80, 10, 100, 100), (160, 0, 360, 200))
    assert len(group_windows((first, second))) == 2


def test_disconnected_windows():
    first = SearchWindow(0, (0, 0, 50, 50), (0, 0, 100, 100))
    second = SearchWindow(1, (80, 0, 120, 50), (160, 0, 240, 100))
    assert len(group_windows((first, second))) == 2


def test_clip_tiles():
    assert clip_tiles(((-4, 0, 12, 10), (8, 8, 9, 9), (15, 15, 1, 1)), 10, 10) == (
        (0, 0, 8, 10),
        (8, 8, 10, 10),
    )


def test_empty():
    assert group_windows(()) == ()
    assert clip_tiles((), 100, 100) == ()


def test_scale_selection():
    sizes = (16, 20, 24, 28, 32, 36, 44, 56, 72, 96)
    assert view_search_sizes(sizes, overview_min_extent=24, view_scale=1.0) == (
        24,
        28,
        32,
        36,
        44,
        56,
        72,
        96,
    )
    assert view_search_sizes(sizes, overview_min_extent=24, view_scale=1.4447) == (
        32,
        36,
        44,
        56,
        72,
        96,
    )


def test_scale_selection_retains_lower_neighbor():
    assert view_search_sizes((16, 24, 32), overview_min_extent=20, view_scale=0.5) == (
        16,
        24,
        32,
    )


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_invalid_scale(scale):
    with pytest.raises(ValueError, match="camera scale"):
        view_search_sizes((16, 24), overview_min_extent=24, view_scale=scale)
