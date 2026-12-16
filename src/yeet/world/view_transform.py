from dataclasses import dataclass, replace
from math import ceil, isfinite

from yeet.world.geometry import BoundingBox, FrameSize, Point
from yeet.world.state import WorldState


@dataclass(frozen=True, slots=True)
class ViewTransform:
    scale: float
    origin: Point

    def __post_init__(self):
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid view scale")

    def to_canonical(self, point: Point) -> Point:
        return Point(
            self.origin.x + (point.x - self.origin.x) / self.scale,
            self.origin.y + (point.y - self.origin.y) / self.scale,
        )

    def to_screen(self, point: Point) -> Point:
        return Point(
            self.origin.x + (point.x - self.origin.x) * self.scale,
            self.origin.y + (point.y - self.origin.y) * self.scale,
        )

    def canonical_distance(self, distance: float) -> float:
        return distance / self.scale

    def screen_distance(self, distance: float) -> float:
        return distance * self.scale

    def canonical_box(self, bbox: BoundingBox) -> BoundingBox:
        if self.scale == 1.0:
            return bbox

        first = self.to_canonical(Point(bbox.x, bbox.y))

        second = self.to_canonical(Point(bbox.right, bbox.bottom))

        x = round(first.x)
        y = round(first.y)

        return BoundingBox(
            x=x,
            y=y,
            width=max(1, round(second.x) - x),
            height=max(1, round(second.y) - y),
        )

    def canonical_ground(self, ground_y: float) -> float:
        return self.to_canonical(Point(self.origin.x, ground_y)).y


@dataclass(frozen=True, slots=True)
class CanonicalView:
    state: WorldState
    transform: ViewTransform
    ground_y: float

    @property
    def scale(self):
        return self.transform.scale

    def screen_pullback(self, distance):
        return self.transform.screen_distance(distance)


def normalize_entity(entity, transform):
    observation = entity.observation

    bbox = transform.canonical_box(observation.bbox)

    center = transform.to_canonical(observation.center)

    if not bbox.contains(center):
        center = bbox.center

    return replace(
        entity,
        observation=replace(
            observation,
            bbox=bbox,
            center=center,
        ),
    )


def normalize_world(
    state: WorldState,
    ground_y: float,
) -> CanonicalView:
    if state.slingshot is None:
        raise ValueError("Missing slingshot")

    if not isfinite(ground_y):
        raise ValueError("Invalid ground position")

    if not 0 <= ground_y < state.frame_size.height:
        raise ValueError("Ground outside frame")

    scale = state.slingshot.scale

    transform = ViewTransform(
        scale=scale,
        origin=Point(0, 0),
    )

    if scale == 1.0:
        return CanonicalView(
            state=state,
            transform=transform,
            ground_y=ground_y,
        )

    frame = FrameSize(
        width=ceil(state.frame_size.width / scale),
        height=ceil(state.frame_size.height / scale),
    )

    canonical = replace(
        state,
        frame_size=frame,
        birds=tuple(normalize_entity(entity, transform) for entity in state.birds),
        pigs=tuple(normalize_entity(entity, transform) for entity in state.pigs),
        blocks=tuple(normalize_entity(entity, transform) for entity in state.blocks),
        slingshot=replace(
            state.slingshot,
            bbox=transform.canonical_box(state.slingshot.bbox),
            anchor=transform.to_canonical(state.slingshot.anchor),
            scale=1.0,
        ),
    )

    return CanonicalView(
        state=canonical,
        transform=transform,
        ground_y=transform.canonical_ground(ground_y),
    )
