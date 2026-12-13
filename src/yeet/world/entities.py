from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from yeet.world.abilities import (
    AbilityProfile,
    AbilityState,
    BirdSpecies,
)
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)


class BirdStatus(StrEnum):
    LOADED = "loaded"
    WAITING = "waiting"
    IN_FLIGHT = "in_flight"
    SPENT = "spent"
    UNKNOWN = "unknown"


class PigVariant(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    HELMETED = "helmeted"
    KING = "king"
    UNKNOWN = "unknown"


class Material(StrEnum):
    WOOD = "wood"
    ICE = "ice"
    STONE = "stone"
    TNT = "tnt"
    TERRAIN = "terrain"
    UNKNOWN = "unknown"


class ObjectShape(StrEnum):
    RECTANGLE = "rectangle"
    CIRCLE = "circle"
    TRIANGLE = "triangle"
    POLYGON = "polygon"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class EntityObservation:
    id: int
    center: Point
    bbox: BoundingBox
    score: float

    def __post_init__(self) -> None:
        if type(self.id) is not int or self.id <= 0:
            raise ValueError("Entity ID must be a positive integer")

        if not isinstance(self.center, Point):
            raise TypeError("Invalid entity center")

        if not isinstance(self.bbox, BoundingBox):
            raise TypeError("Invalid entity bounding box")

        if not self.bbox.contains(self.center):
            raise ValueError("Entity center must lie inside its bounding box")

        if not isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("Invalid detection score")


@dataclass(frozen=True, slots=True)
class Bird:
    observation: EntityObservation
    species: BirdSpecies
    ability: AbilityProfile
    ability_state: AbilityState = AbilityState.UNKNOWN
    status: BirdStatus = BirdStatus.UNKNOWN

    def __post_init__(self) -> None:
        if not isinstance(self.observation, EntityObservation):
            raise TypeError("Invalid bird observation")

        if not isinstance(self.species, BirdSpecies):
            raise TypeError("Invalid bird species")

        if not isinstance(self.ability, AbilityProfile):
            raise TypeError("Invalid ability profile")

        if not isinstance(self.ability_state, AbilityState):
            raise TypeError("Invalid ability state")

        if not isinstance(self.status, BirdStatus):
            raise TypeError("Invalid bird status")

        if self.ability.ability.value == "none" and self.ability_state not in (
            AbilityState.UNAVAILABLE,
            AbilityState.UNKNOWN,
        ):
            raise ValueError("Bird without ability cannot activate one")

    @property
    def id(self) -> int:
        return self.observation.id

    @property
    def center(self) -> Point:
        return self.observation.center

    @property
    def bbox(self) -> BoundingBox:
        return self.observation.bbox

    @property
    def score(self) -> float:
        return self.observation.score

    @property
    def is_loaded(self) -> bool:
        return self.status == BirdStatus.LOADED

    @property
    def can_activate(self) -> bool:
        return (
            self.status == BirdStatus.IN_FLIGHT
            and self.ability.requires_activation
            and self.ability_state == AbilityState.READY
        )


@dataclass(frozen=True, slots=True)
class Pig:
    observation: EntityObservation
    variant: PigVariant = PigVariant.UNKNOWN

    def __post_init__(self) -> None:
        if not isinstance(self.observation, EntityObservation):
            raise TypeError("Invalid pig observation")

        if not isinstance(self.variant, PigVariant):
            raise TypeError("Invalid pig variant")

    @property
    def id(self) -> int:
        return self.observation.id

    @property
    def center(self) -> Point:
        return self.observation.center

    @property
    def bbox(self) -> BoundingBox:
        return self.observation.bbox

    @property
    def score(self) -> float:
        return self.observation.score


@dataclass(frozen=True, slots=True)
class Block:
    observation: EntityObservation
    material: Material = Material.UNKNOWN
    shape: ObjectShape = ObjectShape.UNKNOWN
    rotation: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.observation, EntityObservation):
            raise TypeError("Invalid block observation")

        if not isinstance(self.material, Material):
            raise TypeError("Invalid material")

        if not isinstance(self.shape, ObjectShape):
            raise TypeError("Invalid object shape")

        if self.rotation is not None and not isfinite(self.rotation):
            raise ValueError("Invalid block rotation")

    @property
    def id(self) -> int:
        return self.observation.id

    @property
    def center(self) -> Point:
        return self.observation.center

    @property
    def bbox(self) -> BoundingBox:
        return self.observation.bbox

    @property
    def score(self) -> float:
        return self.observation.score


@dataclass(frozen=True, slots=True)
class Slingshot:
    bbox: BoundingBox
    anchor: Point
    scale: float
    score: float
    method: str
    reused: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.bbox, BoundingBox):
            raise TypeError("Invalid slingshot bounding box")

        if not isinstance(self.anchor, Point):
            raise TypeError("Invalid slingshot anchor")

        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid slingshot scale")

        if not isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("Invalid slingshot score")

        if not isinstance(self.method, str):
            raise TypeError("Invalid detection method type")

        if not self.method.strip():
            raise ValueError("Invalid detection method")

        if type(self.reused) is not bool:
            raise ValueError("Invalid cache status")

    @property
    def coordinates(self) -> SlingshotCoordinates:
        return SlingshotCoordinates(
            origin=self.anchor,
            scale=self.scale,
        )

    def relative_position(self, point: Point) -> Point:
        return self.coordinates.to_relative(point)

    def screen_position(self, point: Point) -> Point:
        return self.coordinates.to_screen(point)
