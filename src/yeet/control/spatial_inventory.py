from dataclasses import dataclass, replace
from math import hypot, inf

import numpy as np

from yeet.control.post_shot_consensus import (
    InventoryObservation,
    resolve_inventory,
)
from yeet.vision.assignment import solve_assignment
from yeet.world.geometry import BoundingBox
from yeet.world.state import WorldState


@dataclass(frozen=True, slots=True)
class InventoryFrame:
    queue: tuple[BoundingBox, ...]
    loaded_box: BoundingBox | None
    loaded_species: str | None
    blocks: int

    @property
    def birds(self) -> int:
        return len(self.queue) + int(self.loaded_box is not None)

    @classmethod
    def from_state(
        cls,
        state: WorldState,
        *,
        check_blocks: bool = True,
    ):
        loaded = state.loaded_bird

        return cls(
            queue=tuple(bird.bbox for bird in state.birds if bird is not loaded),
            loaded_box=loaded.bbox if loaded is not None else None,
            loaded_species=(loaded.species.value if loaded is not None else None),
            blocks=len(state.blocks) if check_blocks else 0,
        )


@dataclass(frozen=True, slots=True)
class SpatialInventoryConsensus:
    observation: InventoryObservation | None
    samples: int
    support: int
    confidence: float
    queue_support: tuple[int, ...]
    reason: str
    loaded_box: BoundingBox | None

    @property
    def stable(self) -> bool:
        return self.observation is not None


def loaded_region_matches(reference, current, bbox):
    if bbox is None:
        return False

    if reference.shape != current.shape:
        return False

    if (
        reference.ndim != 3
        or reference.shape[2] != 3
        or reference.dtype != np.uint8
        or current.dtype != np.uint8
    ):
        return False

    height, width = reference.shape[:2]

    if bbox.x < 0 or bbox.y < 0 or bbox.right > width or bbox.bottom > height:
        return False

    first = reference[
        bbox.y : bbox.bottom,
        bbox.x : bbox.right,
    ].astype(np.int16)

    second = current[
        bbox.y : bbox.bottom,
        bbox.x : bbox.right,
    ].astype(np.int16)

    difference = np.abs(first - second).max(axis=2)

    mean = float(difference.mean())

    changed = np.count_nonzero(difference > 24) / difference.size

    return mean <= 8.0 and changed <= 0.10


def retain_loaded_reference(
    reference_image,
    current_image,
    reference,
    observed,
    reference_sling,
    current_sling,
):
    if observed.loaded_box is not None or observed.loaded_species is not None:
        return observed

    if (
        reference.loaded_box is None
        or reference.loaded_species is None
        or reference_sling is None
        or current_sling is None
        or reference.blocks != observed.blocks
    ):
        return observed

    if reference_sling.iou(current_sling) < 0.85:
        return observed

    if any(box.iou(reference.loaded_box) > 0.15 for box in observed.queue):
        return observed

    if not loaded_region_matches(
        reference_image,
        current_image,
        reference.loaded_box,
    ):
        return observed

    return replace(
        observed,
        loaded_box=reference.loaded_box,
        loaded_species=reference.loaded_species,
    )


def association_cost(
    first: BoundingBox,
    second: BoundingBox,
) -> float:
    extent = min(
        max(first.width, first.height),
        max(second.width, second.height),
    )

    largest = max(
        first.width,
        first.height,
        second.width,
        second.height,
    )

    if extent / largest < 0.5:
        return inf

    distance = first.center.distance_to(second.center)
    tolerance = max(4.0, extent * 0.5)

    return distance / tolerance if distance <= tolerance else inf


def queue_association_cost(
    first: BoundingBox,
    second: BoundingBox,
) -> float:
    extent = min(
        max(first.width, first.height),
        max(second.width, second.height),
    )

    largest = max(
        first.width,
        first.height,
        second.width,
        second.height,
    )

    if extent / largest < 0.5:
        return inf

    horizontal = max(
        4.0,
        extent * 0.5,
    )

    vertical = max(
        horizontal,
        min(first.height, second.height) * 0.85,
    )

    distance = hypot(
        (first.center.x - second.center.x) / horizontal,
        (first.center.y - second.center.y) / vertical,
    )

    return distance if distance <= 1.0 else inf


def resolve_spatial_inventory(
    frames: tuple[InventoryFrame, ...],
    *,
    minimum_track_support: int = 2,
) -> SpatialInventoryConsensus:
    if minimum_track_support < 2:
        raise ValueError("Invalid track support")

    context = resolve_inventory(
        tuple(
            InventoryObservation(
                0,
                frame.blocks,
                frame.loaded_species,
            )
            for frame in frames
        ),
    )

    tracks: list[tuple[BoundingBox, int]] = []
    observation = None
    anchor = None
    support = context.support
    confidence = context.confidence

    def result(reason: str):
        return SpatialInventoryConsensus(
            observation,
            len(frames),
            support,
            confidence,
            tuple(count for _, count in tracks),
            reason,
            anchor,
        )

    if context.observation is None or not context.observation.loaded:
        return result("unstable_context")

    candidates = tuple(
        frame
        for frame in frames
        if frame.blocks == context.observation.blocks
        and frame.loaded_species == context.observation.loaded_species
        and frame.loaded_box is not None
    )

    def compatible(reference):
        return tuple(
            frame
            for frame in candidates
            if association_cost(
                reference.loaded_box,
                frame.loaded_box,
            )
            != inf
        )

    if not candidates:
        return result("missing_loaded_box")

    clusters = tuple(compatible(frame) for frame in candidates)

    best = max(
        range(len(clusters)),
        key=lambda index: len(clusters[index]),
    )

    selected = clusters[best]
    anchor = candidates[best].loaded_box

    support = len(selected)
    confidence = support / len(frames)

    if support < 3 or confidence < 0.75:
        return result("unstable_loaded_geometry")

    for frame in selected:
        boxes = sorted(
            frame.queue,
            key=lambda box: box.as_tuple(),
        )

        matches = solve_assignment(
            [
                [queue_association_cost(reference, box) for box in boxes]
                for reference, _ in tracks
            ],
            column_count=len(boxes),
        )

        for row, _ in matches.pairs:
            reference, track_support = tracks[row]
            tracks[row] = reference, track_support + 1

        tracks.extend((boxes[index], 1) for index in matches.unmatched_columns)

    confirmed = tuple(box for box, support in tracks if support >= 2)

    count = len(confirmed) + 1

    if len(frames) < 4 or any(
        2 <= support < minimum_track_support for _, support in tracks
    ):
        return result("insufficient_track_support")

    if count < max(frame.birds for frame in frames):
        return result("unconfirmed_extra_detection")

    if any(
        queue_association_cost(first, second) != inf
        for index, first in enumerate(confirmed)
        for second in confirmed[index + 1 :]
    ):
        return result("overlapping_tracks")

    observation = InventoryObservation(
        count,
        context.observation.blocks,
        context.observation.loaded_species,
    )

    return result("confirmed")
