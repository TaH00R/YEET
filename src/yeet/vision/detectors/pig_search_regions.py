from dataclasses import dataclass
from math import ceil, isfinite

from yeet.vision.detectors.base import Detection


@dataclass(frozen=True, slots=True)
class PigSearchRegionConfig:
    padding_ratio: float = 0.75
    min_extent: int = 12
    max_extent: int = 128
    max_regions: int = 24
    min_score: float = 0.40

    def __post_init__(self):
        if not isfinite(self.padding_ratio) or self.padding_ratio < 0:
            raise ValueError("Invalid padding ratio")

        if not 0 < self.min_extent <= self.max_extent:
            raise ValueError("Invalid extent range")

        if self.max_regions <= 0:
            raise ValueError("Invalid region budget")

        if not isfinite(self.min_score) or not 0 <= self.min_score <= 1:
            raise ValueError("Invalid minimum score")


def region_iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second

    iw = max(
        0,
        min(ax + aw, bx + bw) - max(ax, bx),
    )

    ih = max(
        0,
        min(ay + ah, by + bh) - max(ay, by),
    )

    intersection = iw * ih
    union = aw * ah + bw * bh - intersection

    return intersection / union if union > 0 else 0.0


def build_pig_search_regions(
    candidates: tuple[Detection, ...],
    width: int,
    height: int,
    config: PigSearchRegionConfig | None = None,
) -> tuple[tuple[int, int, int, int], ...]:
    config = config or PigSearchRegionConfig()

    if width <= 0 or height <= 0:
        raise ValueError("Invalid frame dimensions")

    regions = []

    ordered = sorted(
        candidates,
        key=lambda candidate: (
            -candidate.score,
            -candidate.area,
            candidate.bbox,
        ),
    )

    for candidate in ordered:
        if (
            candidate.kind != "pig"
            or not isfinite(candidate.score)
            or candidate.score < config.min_score
        ):
            continue

        x, y, w, h = candidate.bbox

        if w <= 0 or h <= 0:
            continue

        extent = max(w, h)

        if not config.min_extent <= extent <= config.max_extent:
            continue

        padding = ceil(extent * config.padding_ratio)

        x0 = max(0, x - padding)
        y0 = max(0, y - padding)

        x1 = min(
            width,
            x + w + padding,
        )

        y1 = min(
            height,
            y + h + padding,
        )

        if x1 <= x0 or y1 <= y0:
            continue

        region = (
            x0,
            y0,
            x1 - x0,
            y1 - y0,
        )

        if any(region_iou(region, existing) >= 0.65 for existing in regions):
            continue

        regions.append(region)

        if len(regions) >= config.max_regions:
            break

    return tuple(regions)
