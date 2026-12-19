from dataclasses import dataclass
from math import hypot, isfinite

from yeet.vision.detectors.base import Detection

FRAGMENT_SPECIES = {
    "red": frozenset({"orange", "white", "black"}),
    "yellow": frozenset({"orange", "white", "black"}),
    "blue": frozenset({"orange", "white", "black"}),
    "black": frozenset({"orange", "yellow", "white"}),
    "white": frozenset({"orange", "yellow", "black"}),
    "green": frozenset({"orange", "yellow", "white", "black"}),
    "terence": frozenset({"orange", "white", "black"}),
    "orange": frozenset({"yellow", "white", "black"}),
    "pink": frozenset({"orange", "white", "black"}),
}


@dataclass(frozen=True, slots=True)
class BirdAssociationConfig:
    max_fragment_area_ratio: float = 0.35
    min_containment: float = 0.60
    max_center_distance: float = 0.85
    max_fragment_extent_ratio: float = 0.65
    min_body_score: float = 0.40

    def __post_init__(self) -> None:
        thresholds = (
            self.max_fragment_area_ratio,
            self.min_containment,
            self.max_center_distance,
            self.max_fragment_extent_ratio,
            self.min_body_score,
        )

        if any(not isfinite(value) or not 0 < value <= 1 for value in thresholds):
            raise ValueError("Invalid association thresholds")


@dataclass(frozen=True, slots=True)
class FragmentAssociation:
    fragment: Detection
    parent: Detection
    containment: float
    area_ratio: float
    normalized_distance: float


@dataclass(frozen=True, slots=True)
class BirdAssociationResult:
    detections: tuple[Detection, ...]
    fragments: tuple[FragmentAssociation, ...]
    input_count: int
    comparisons: int

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def removed_count(self) -> int:
        return len(self.fragments)

    @property
    def reduction(self) -> float:
        if self.input_count == 0:
            return 0.0

        return self.removed_count / self.input_count


def containment(
    inner: tuple[int, int, int, int],
    outer: tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = inner
    bx, by, bw, bh = outer

    if min(aw, ah, bw, bh) <= 0:
        return 0.0

    width = max(
        0,
        min(ax + aw, bx + bw) - max(ax, bx),
    )

    height = max(
        0,
        min(ay + ah, by + bh) - max(ay, by),
    )

    return width * height / (aw * ah)


def evaluate_fragment(
    fragment: Detection,
    parent: Detection,
    config: BirdAssociationConfig,
) -> FragmentAssociation | None:
    if parent.score < config.min_body_score:
        return None

    allowed = FRAGMENT_SPECIES.get(parent.kind)

    if allowed is None or fragment.kind not in allowed:
        return None

    if parent.area <= 0 or fragment.area <= 0:
        return None

    area_ratio = fragment.area / parent.area

    if area_ratio > config.max_fragment_area_ratio:
        return None

    _, _, fw, fh = fragment.bbox
    _, _, pw, ph = parent.bbox

    if min(fw, fh, pw, ph) <= 0:
        return None

    extent_ratio = max(fw, fh) / max(pw, ph)

    if extent_ratio > config.max_fragment_extent_ratio:
        return None

    overlap = containment(fragment.bbox, parent.bbox)

    if overlap < config.min_containment:
        return None

    fx, fy = fragment.center
    px, py = parent.center

    distance = hypot(fx - px, fy - py) / max(pw, ph)

    if distance > config.max_center_distance:
        return None

    return FragmentAssociation(
        fragment=fragment,
        parent=parent,
        containment=overlap,
        area_ratio=area_ratio,
        normalized_distance=distance,
    )


class BirdComponentAssociator:
    def __init__(
        self,
        config: BirdAssociationConfig | None = None,
    ) -> None:
        self.config = config if config is not None else BirdAssociationConfig()

    def associate(
        self,
        detections: tuple[Detection, ...],
    ) -> BirdAssociationResult:
        ordered = sorted(
            detections,
            key=lambda item: (
                -item.area,
                -item.score,
                item.kind,
                item.bbox,
            ),
        )

        retained: list[Detection] = []
        fragments: list[FragmentAssociation] = []
        comparisons = 0

        for candidate in ordered:
            best = None
            best_key = None

            for parent in retained:
                comparisons += 1

                association = evaluate_fragment(
                    candidate,
                    parent,
                    self.config,
                )

                if association is None:
                    continue

                key = (
                    association.containment,
                    -association.normalized_distance,
                    parent.score,
                )

                if best_key is None or key > best_key:
                    best = association
                    best_key = key

            if best is None:
                retained.append(candidate)
            else:
                fragments.append(best)

        retained.sort(
            key=lambda item: (
                item.center,
                item.kind,
                item.bbox,
            ),
        )

        return BirdAssociationResult(
            detections=tuple(retained),
            fragments=tuple(fragments),
            input_count=len(detections),
            comparisons=comparisons,
        )
