from dataclasses import dataclass
from math import isfinite

type Bounds = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class SearchWindow:
    index: int
    bounds: Bounds
    tile: Bounds


@dataclass(frozen=True, slots=True)
class SearchBand:
    bounds: Bounds
    windows: tuple[SearchWindow, ...]


def area(bounds: Bounds) -> int:
    x0, y0, x1, y1 = bounds
    return (x1 - x0) * (y1 - y0)


def union(first: Bounds, second: Bounds) -> Bounds:
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def clip_tiles(
    regions: tuple[Bounds, ...],
    width: int,
    height: int,
) -> tuple[Bounds, ...]:
    tiles = []
    for x, y, w, h in regions:
        bounds = (
            max(0, x),
            max(0, y),
            min(width, x + w),
            min(height, y + h),
        )
        if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
            tiles.append(bounds)
    return tuple(tiles)


def group_windows(
    windows: tuple[SearchWindow, ...],
) -> tuple[SearchBand, ...]:
    ordered = sorted(
        windows, key=lambda item: (item.tile[1], item.bounds[0], item.index)
    )
    bands = []
    members: list[SearchWindow] = []
    combined: Bounds | None = None

    for window in ordered:
        if combined is not None:
            merged = union(combined, window.bounds)
            same_row = members[0].tile[1] == window.tile[1]
            overlaps = (
                window.bounds[0] < combined[2]
                and window.bounds[1] < combined[3]
                and window.bounds[3] > combined[1]
            )
            if (
                same_row
                and overlaps
                and area(merged) <= area(combined) + area(window.bounds)
            ):
                combined = merged
                members.append(window)
                continue
            bands.append(SearchBand(combined, tuple(members)))

        combined = window.bounds
        members = [window]

    if combined is not None:
        bands.append(SearchBand(combined, tuple(members)))
    return tuple(bands)


def view_search_sizes(
    sizes: tuple[int, ...],
    *,
    overview_min_extent: float,
    view_scale: float,
) -> tuple[int, ...]:
    if not isfinite(overview_min_extent) or overview_min_extent <= 0:
        raise ValueError("Invalid overview minimum extent")
    if not isfinite(view_scale) or view_scale <= 0:
        raise ValueError("Invalid camera scale")
    if not sizes or any(size < 8 for size in sizes):
        raise ValueError("Invalid sprite sizes")

    ordered = sorted(set(sizes))
    projected = overview_min_extent * view_scale
    if not isfinite(projected):
        raise ValueError("Invalid projected extent")

    minimum = max((size for size in ordered if size <= projected), default=ordered[0])
    return tuple(size for size in ordered if size >= minimum)
