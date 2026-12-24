import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from yeet.vision.detectors.inventory_reconciliation import (
    reconcile_inventory,
)
from yeet.vision.detectors.species_router import BIRD_KINDS


@dataclass(frozen=True, slots=True)
class LevelInventory:
    episode: str
    level: str
    birds: dict
    pigs: int
    abilities: dict
    unknown_birds: dict

    @property
    def identity(self):
        return self.episode, self.level

    @property
    def recognized_inventory(self):
        return not self.unknown_birds and set(self.birds).issubset(BIRD_KINDS)

    @classmethod
    def from_record(cls, record):
        return cls(
            episode=record["episode"],
            level=record["level"],
            birds=dict(record["birds"]),
            pigs=sum(record["pigs"].values()),
            abilities=dict(record.get("abilities", {})),
            unknown_birds=dict(record.get("unknown_bird_definitions", {})),
        )


class MetadataCatalog:
    def __init__(self, records):
        self.levels = {}

        for record in records:
            inventory = LevelInventory.from_record(record)

            if inventory.identity in self.levels:
                raise ValueError(f"Duplicate level: {inventory.identity}")

            self.levels[inventory.identity] = inventory

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())

        return cls(payload["levels"])

    def get(self, episode, level):
        return self.levels[(episode, level)]

    def rank(self, entities, episode=None):
        birds = Counter(
            entity["kind"] for entity in entities if entity["kind"] in BIRD_KINDS
        )

        pigs = sum(entity["kind"] == "pig" for entity in entities)

        candidates = []

        for inventory in self.levels.values():
            if episode is not None and inventory.episode != episode:
                continue

            kinds = set(birds) | set(inventory.birds)

            bird_distance = sum(
                abs(birds.get(kind, 0) - inventory.birds.get(kind, 0)) for kind in kinds
            )

            pig_distance = abs(pigs - inventory.pigs)

            candidates.append(
                (
                    bird_distance + pig_distance,
                    inventory,
                )
            )

        return sorted(
            candidates,
            key=lambda item: (
                item[0],
                item[1].episode,
                item[1].level,
            ),
        )


def reconcile_level(
    entities,
    inventory,
    *,
    identity_verified=False,
    initial_frame=False,
):
    trusted = identity_verified and inventory.recognized_inventory

    return reconcile_inventory(
        entities,
        inventory.birds,
        inventory.pigs,
        identity_verified=trusted,
        initial_frame=initial_frame,
    )
