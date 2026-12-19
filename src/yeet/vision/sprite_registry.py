from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import cv2
import numpy as np


class SpriteState(StrEnum):
    IDLE = "idle"
    BLINK = "blink"
    FLYING = "flying"
    COLLISION = "collision"
    SPECIAL = "special"
    UNKNOWN = "unknown"


BIRD_PREFIXES = (
    ("BIRD_BIG_BROTHER", "terence"),
    ("BIRD_BOOMERANG", "green"),
    ("BIRD_PUFFER", "orange"),
    ("BIRD_YELLOW", "yellow"),
    ("BIRD_WHITE", "white"),
    ("BIRD_BLACK", "black"),
    ("BIRD_GREEN", "white"),
    ("BIRD_BLUE", "blue"),
    ("BIRD_PINK", "pink"),
    ("BIRD_GREY", "black"),
    ("BIRD_RED", "red"),
)

SPECIES = (
    "red",
    "yellow",
    "blue",
    "black",
    "white",
    "green",
    "terence",
    "orange",
    "pink",
    "pig",
)

STATE_SUFFIXES = (
    ("_BLINK", SpriteState.BLINK),
    ("_FLYING", SpriteState.FLYING),
    ("_COLLISION", SpriteState.COLLISION),
    ("_SPECIAL", SpriteState.SPECIAL),
    ("_RELEASE", SpriteState.SPECIAL),
    ("_YELL", SpriteState.SPECIAL),
)


@dataclass(frozen=True, slots=True)
class Sprite:
    name: str
    species: str
    state: SpriteState
    image: np.ndarray
    mask: np.ndarray
    gray: np.ndarray
    source: Path

    @property
    def width(self) -> int:
        return self.image.shape[1]

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def active_pixels(self) -> int:
        return int(np.count_nonzero(self.mask))

    @property
    def memory_bytes(self) -> int:
        return self.image.nbytes + self.mask.nbytes + self.gray.nbytes


def identify_species(name: str) -> str | None:
    name = name.upper()

    if name.startswith("PIGLETTE_"):
        return "pig"

    if name.startswith("BIRD_GREY_BLUE"):
        return None

    for prefix, species in BIRD_PREFIXES:
        if name == prefix or name.startswith(f"{prefix}_"):
            return species

    return None


def identify_state(name: str) -> SpriteState:
    name = name.upper()

    if name == "BIRD_PUFFER_1":
        return SpriteState.IDLE

    if name == "BIRD_PUFFER_2":
        return SpriteState.SPECIAL

    if name.startswith("PIGLETTE_"):
        if name.endswith("_BLINK"):
            return SpriteState.BLINK

        if name.endswith("_SMILE"):
            return SpriteState.SPECIAL

        return SpriteState.IDLE

    for suffix, state in STATE_SUFFIXES:
        if name.endswith(suffix):
            return state

    if any(name == prefix for prefix, _ in BIRD_PREFIXES):
        return SpriteState.IDLE

    if name.startswith("PIGLETTE_"):
        return SpriteState.UNKNOWN

    return SpriteState.UNKNOWN


def load_sprite(path: Path) -> Sprite | None:
    name = path.stem.upper()
    species = identify_species(name)

    if species is None:
        return None

    raw = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED,
    )

    if raw is None:
        raise ValueError(f"Unable to read sprite: {path}")

    if raw.ndim != 3 or raw.shape[2] != 4:
        raise ValueError(f"Sprite requires alpha channel: {path}")

    alpha = raw[:, :, 3]
    mask = (alpha >= 128).astype(np.uint8) * 255

    points = cv2.findNonZero(mask)

    if points is None:
        return None

    x, y, w, h = cv2.boundingRect(points)

    if w < 4 or h < 4:
        return None

    image = np.ascontiguousarray(raw[y : y + h, x : x + w, :3])

    mask = np.ascontiguousarray(mask[y : y + h, x : x + w])

    if np.count_nonzero(mask) < 16:
        return None

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    image.setflags(write=False)
    mask.setflags(write=False)
    gray.setflags(write=False)

    return Sprite(
        name=name,
        species=species,
        state=identify_state(name),
        image=image,
        mask=mask,
        gray=gray,
        source=path,
    )


class SpriteRegistry:
    def __init__(self, directory: Path):
        if not directory.is_dir():
            raise FileNotFoundError(directory)

        sprites = []
        ignored = []

        for path in sorted(directory.rglob("*.png")):
            if path.stem.lower() == "atlas":
                continue

            sprite = load_sprite(path)

            if sprite is None:
                ignored.append(path.stem)
                continue

            sprites.append(sprite)

        self._sprites = tuple(sprites)
        self._ignored = tuple(ignored)

        self._by_species = {
            species: tuple(
                sprite for sprite in self._sprites if sprite.species == species
            )
            for species in SPECIES
        }

    @property
    def sprites(self) -> tuple[Sprite, ...]:
        return self._sprites

    @property
    def ignored(self) -> tuple[str, ...]:
        return self._ignored

    @property
    def count(self) -> int:
        return len(self._sprites)

    @property
    def memory_bytes(self) -> int:
        return sum(sprite.memory_bytes for sprite in self._sprites)

    @property
    def missing_species(self) -> tuple[str, ...]:
        return tuple(species for species in SPECIES if not self._by_species[species])

    def get(
        self,
        species: str,
        states: tuple[SpriteState, ...] | None = None,
    ) -> tuple[Sprite, ...]:
        sprites = self._by_species.get(species, ())

        if states is None:
            return sprites

        return tuple(sprite for sprite in sprites if sprite.state in states)
