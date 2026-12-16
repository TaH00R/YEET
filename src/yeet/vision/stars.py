from dataclasses import dataclass
from enum import Enum
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from yeet.vision.result_stability import star_coverages
from yeet.vision.state import GameState


class StarState(Enum):
    EMPTY = "empty"
    FILLED = "filled"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class StarConfig:
    empty_threshold: float = 0.05
    filled_threshold: float = 0.15

    def __post_init__(self) -> None:
        if not all(
            isfinite(value)
            for value in (
                self.empty_threshold,
                self.filled_threshold,
            )
        ):
            raise ValueError("Non-finite star threshold")

        if not (0 <= self.empty_threshold < self.filled_threshold <= 1):
            raise ValueError("Invalid star thresholds")


@dataclass(frozen=True, slots=True)
class StarRecognition:
    count: int | None
    states: tuple[StarState, ...]
    coverages: tuple[float, ...]
    reason: str

    @property
    def valid(self) -> bool:
        return self.count is not None

    @property
    def mastered(self) -> bool:
        return self.count == 3


class StarRecognizer:
    def __init__(
        self,
        config: StarConfig | None = None,
    ) -> None:
        self.config = config or StarConfig()

    def classify(
        self,
        coverage: float,
    ) -> StarState:
        if not isfinite(coverage) or not 0 <= coverage <= 1:
            raise ValueError("Invalid star coverage")

        if coverage <= self.config.empty_threshold:
            return StarState.EMPTY

        if coverage >= self.config.filled_threshold:
            return StarState.FILLED

        return StarState.UNCERTAIN

    def recognize_coverages(
        self,
        coverages: tuple[float, ...],
        *,
        state: GameState,
        stabilized: bool,
    ) -> StarRecognition:
        if len(coverages) != 3:
            raise ValueError("Expected three star coverages")

        states = tuple(self.classify(value) for value in coverages)

        def result(count, reason):
            return StarRecognition(
                count=count,
                states=states,
                coverages=coverages,
                reason=reason,
            )

        if state is not GameState.VICTORY:
            return result(None, "not_victory")

        if not stabilized:
            return result(None, "not_stabilized")

        if StarState.UNCERTAIN in states:
            return result(None, "uncertain_coverage")

        count = states.count(StarState.FILLED)

        if count == 0:
            return result(None, "no_filled_stars")

        expected = (StarState.FILLED,) * count + (StarState.EMPTY,) * (3 - count)

        if states != expected:
            return result(None, "invalid_star_order")

        return result(count, "recognized")

    def recognize(
        self,
        frame: NDArray[np.uint8],
        *,
        state: GameState,
        stabilized: bool,
    ) -> StarRecognition:
        return self.recognize_coverages(
            star_coverages(frame),
            state=state,
            stabilized=stabilized,
        )
