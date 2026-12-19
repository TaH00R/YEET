from collections import Counter, deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EntityCounts:
    birds: int
    pigs: int
    blocks: int
    loaded: bool

    def __post_init__(self):
        if (
            min(
                self.birds,
                self.pigs,
                self.blocks,
            )
            < 0
        ):
            raise ValueError("Invalid entity count")


@dataclass(frozen=True, slots=True)
class ConsensusResult:
    counts: EntityCounts | None
    observations: int
    agreements: int
    confidence: float
    stable: bool


class ObservationConsensus:
    def __init__(
        self,
        window_size: int = 5,
        min_agreement: int = 3,
        min_confidence: float = 0.60,
    ):
        if not 1 <= min_agreement <= window_size:
            raise ValueError("Invalid agreement threshold")

        if not 0 < min_confidence <= 1:
            raise ValueError("Invalid confidence threshold")

        self.window_size = window_size
        self.min_agreement = min_agreement
        self.min_confidence = min_confidence

        self._observations = deque(maxlen=window_size)

    def observe(
        self,
        counts: EntityCounts,
    ) -> ConsensusResult:
        self._observations.append(counts)

        return self.snapshot()

    def snapshot(self) -> ConsensusResult:
        total = len(self._observations)

        if total == 0:
            return ConsensusResult(
                counts=None,
                observations=0,
                agreements=0,
                confidence=0.0,
                stable=False,
            )

        frequencies = Counter(self._observations)

        winner = max(
            frequencies,
            key=lambda counts: (
                frequencies[counts],
                counts == self._observations[-1],
            ),
        )

        agreements = frequencies[winner]
        confidence = agreements / total

        stable = (
            agreements >= self.min_agreement
            and confidence >= self.min_confidence
            and winner == self._observations[-1]
        )

        return ConsensusResult(
            counts=winner,
            observations=total,
            agreements=agreements,
            confidence=confidence,
            stable=stable,
        )

    def reset(self):
        self._observations.clear()
