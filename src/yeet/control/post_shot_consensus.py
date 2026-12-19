from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InventoryObservation:
    birds: int
    blocks: int
    loaded_species: str | None

    @property
    def loaded(self) -> bool:
        return self.loaded_species is not None


@dataclass(frozen=True, slots=True)
class InventoryConsensus:
    observation: InventoryObservation | None
    samples: int
    support: int
    confidence: float

    @property
    def stable(self) -> bool:
        return self.observation is not None


def resolve_inventory(
    observations: tuple[InventoryObservation, ...],
    *,
    minimum_support: int = 3,
    minimum_confidence: float = 0.75,
) -> InventoryConsensus:
    if minimum_support < 2:
        raise ValueError("Invalid minimum support")

    if not 0.5 < minimum_confidence <= 1.0:
        raise ValueError("Invalid consensus confidence")

    if not observations:
        return InventoryConsensus(
            None,
            0,
            0,
            0.0,
        )

    observation, support = Counter(
        observations,
    ).most_common(1)[0]

    confidence = support / len(observations)

    stable = support >= minimum_support and confidence >= minimum_confidence

    return InventoryConsensus(
        observation=observation if stable else None,
        samples=len(observations),
        support=support,
        confidence=confidence,
    )
