from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from yeet.world.entities import (
    Bird,
    BirdStatus,
    Block,
    Pig,
    Slingshot,
)
from yeet.world.geometry import (
    FrameSize,
    Point,
    SlingshotCoordinates,
    normalize_point,
)


class WorldPhase(StrEnum):
    UNKNOWN = "unknown"
    MENU = "menu"
    LOADING = "loading"
    PLAYING = "playing"
    PAUSED = "paused"
    WON = "won"
    LOST = "lost"


class ObservationCoverage(StrEnum):
    UNOBSERVED = "unobserved"
    PARTIAL = "partial"
    COMPLETE = "complete"


@dataclass(frozen=True, slots=True)
class PerceptionCoverage:
    birds: ObservationCoverage = ObservationCoverage.UNOBSERVED
    pigs: ObservationCoverage = ObservationCoverage.UNOBSERVED
    blocks: ObservationCoverage = ObservationCoverage.UNOBSERVED

    def __post_init__(self) -> None:
        for value in (self.birds, self.pigs, self.blocks):
            if not isinstance(value, ObservationCoverage):
                raise TypeError("Invalid observation coverage")


@dataclass(frozen=True, slots=True)
class WorldState:
    frame_id: int
    timestamp: float
    frame_size: FrameSize
    phase: WorldPhase = WorldPhase.UNKNOWN
    birds: tuple[Bird, ...] = ()
    pigs: tuple[Pig, ...] = ()
    blocks: tuple[Block, ...] = ()
    slingshot: Slingshot | None = None
    score: int | None = None
    high_score: int | None = None
    coverage: PerceptionCoverage = PerceptionCoverage()

    def __post_init__(self) -> None:
        if type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError("Invalid frame ID")

        if not isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("Invalid timestamp")

        if not isinstance(self.frame_size, FrameSize):
            raise TypeError("Invalid frame size")

        if not isinstance(self.phase, WorldPhase):
            raise TypeError("Invalid world phase")

        if not isinstance(self.coverage, PerceptionCoverage):
            raise TypeError("Invalid perception coverage")

        for collection, expected_type in (
            (self.birds, Bird),
            (self.pigs, Pig),
            (self.blocks, Block),
        ):
            if not isinstance(collection, tuple):
                raise TypeError("Entity collections must be tuples")

            if any(not isinstance(entity, expected_type) for entity in collection):
                raise TypeError("Invalid entity collection")

        for collection, coverage in (
            (self.birds, self.coverage.birds),
            (self.pigs, self.coverage.pigs),
            (self.blocks, self.coverage.blocks),
        ):
            if collection and coverage == ObservationCoverage.UNOBSERVED:
                raise ValueError("Unobserved collection contains entities")

        if self.slingshot is not None:
            if not isinstance(self.slingshot, Slingshot):
                raise TypeError("Invalid slingshot")

            if not self.frame_size.contains(self.slingshot.anchor):
                raise ValueError("Slingshot anchor outside frame")

        for score in (self.score, self.high_score):
            if score is not None and (type(score) is not int or score < 0):
                raise ValueError("Invalid game score")

        ids = set()

        for entity in self.entities:
            if entity.id in ids:
                raise ValueError("Duplicate entity ID")

            ids.add(entity.id)

            if not self.frame_size.contains(entity.center):
                raise ValueError("Entity center outside frame")

        if sum(bird.is_loaded for bird in self.birds) > 1:
            raise ValueError("Multiple loaded birds")

    @property
    def entities(self) -> tuple[Bird | Pig | Block, ...]:
        return self.birds + self.pigs + self.blocks

    @property
    def entity_count(self) -> int:
        return len(self.entities)

    @property
    def bird_count(self) -> int:
        return len(self.birds)

    @property
    def pig_count(self) -> int:
        return len(self.pigs)

    @property
    def block_count(self) -> int:
        return len(self.blocks)

    @property
    def loaded_bird(self) -> Bird | None:
        return next(
            (bird for bird in self.birds if bird.is_loaded),
            None,
        )

    @property
    def waiting_birds(self) -> tuple[Bird, ...]:
        return tuple(bird for bird in self.birds if bird.status == BirdStatus.WAITING)

    @property
    def flying_birds(self) -> tuple[Bird, ...]:
        return tuple(bird for bird in self.birds if bird.status == BirdStatus.IN_FLIGHT)

    @property
    def birds_remaining(self) -> int | None:
        if self.coverage.birds != ObservationCoverage.COMPLETE:
            return None

        if any(bird.status == BirdStatus.UNKNOWN for bird in self.birds):
            return None

        return sum(
            bird.status
            in (
                BirdStatus.LOADED,
                BirdStatus.WAITING,
            )
            for bird in self.birds
        )

    @property
    def terminal(self) -> bool:
        return self.phase in (
            WorldPhase.WON,
            WorldPhase.LOST,
        )

    @property
    def ready_to_plan(self) -> bool:
        return (
            self.phase == WorldPhase.PLAYING
            and self.slingshot is not None
            and self.loaded_bird is not None
            and bool(self.pigs)
            and not self.flying_birds
        )

    @property
    def coordinates(self) -> SlingshotCoordinates | None:
        if self.slingshot is None:
            return None

        return self.slingshot.coordinates

    def entity_by_id(
        self,
        entity_id: int,
    ) -> Bird | Pig | Block | None:
        return next(
            (entity for entity in self.entities if entity.id == entity_id),
            None,
        )

    def normalized_position(self, point: Point) -> Point:
        return normalize_point(
            point,
            self.frame_size,
        )

    def relative_position(self, point: Point) -> Point | None:
        if self.slingshot is None:
            return None

        return self.slingshot.relative_position(point)
