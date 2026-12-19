import cv2
import numpy as np
import pytest

from yeet.vision.sprite_registry import (
    SpriteRegistry,
    SpriteState,
    identify_species,
    identify_state,
    load_sprite,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("BIRD_RED", "red"),
        ("BIRD_YELLOW", "yellow"),
        ("BIRD_BLUE_BLINK", "blue"),
        ("BIRD_GREY", "black"),
        ("BIRD_BLACK", "black"),
        ("BIRD_WHITE", "white"),
        ("BIRD_GREEN", "white"),
        ("BIRD_BOOMERANG_BLINK", "green"),
        ("BIRD_BIG_BROTHER", "terence"),
        ("BIRD_PUFFER_1", "orange"),
        ("BIRD_PINK", "pink"),
        ("PIGLETTE_SMALL_01", "pig"),
        ("PIGLETTE_MEDIUM_01", "pig"),
        ("BIRD_GREY_BLUE", None),
        ("SLING_SHOT_02_BACK", None),
        ("PARTY_HAT_5", None),
        ("BIRD_REDWOOD", None),
    ],
)
def test_species(name, expected):
    assert identify_species(name) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("BIRD_RED", SpriteState.IDLE),
        ("BIRD_RED_BLINK", SpriteState.BLINK),
        ("BIRD_BLUE_FLYING", SpriteState.FLYING),
        ("BIRD_GREEN_COLLISION", SpriteState.COLLISION),
        ("BIRD_GREEN_SPECIAL", SpriteState.SPECIAL),
        ("BIRD_PINK_RELEASE", SpriteState.SPECIAL),
        ("BIRD_PUFFER_YELL", SpriteState.SPECIAL),
        ("BIRD_RED_FEATHERS", SpriteState.UNKNOWN),
    ],
)
def test_state(name, expected):
    assert identify_state(name) == expected


def write_sprite(path):
    image = np.zeros((40, 50, 4), dtype=np.uint8)

    image[10:30, 15:35] = (20, 30, 220, 255)

    assert cv2.imwrite(str(path), image)

    return path


def test_load_sprite(tmp_path):
    path = write_sprite(tmp_path / "BIRD_RED.png")
    sprite = load_sprite(path)

    assert sprite is not None
    assert sprite.species == "red"
    assert sprite.state == SpriteState.IDLE
    assert sprite.width == 20
    assert sprite.height == 20
    assert sprite.active_pixels == 400


def test_immutable_arrays(tmp_path):
    sprite = load_sprite(write_sprite(tmp_path / "BIRD_RED.png"))

    assert sprite is not None
    assert not sprite.image.flags.writeable
    assert not sprite.mask.flags.writeable
    assert not sprite.gray.flags.writeable


def test_transparent_sprite(tmp_path):
    path = tmp_path / "BIRD_RED.png"

    image = np.zeros((40, 40, 4), dtype=np.uint8)

    assert cv2.imwrite(str(path), image)
    assert load_sprite(path) is None


def test_missing_alpha(tmp_path):
    path = tmp_path / "BIRD_RED.png"

    image = np.zeros((40, 40, 3), dtype=np.uint8)

    assert cv2.imwrite(str(path), image)

    with pytest.raises(ValueError, match="alpha"):
        load_sprite(path)


def test_registry(tmp_path):
    write_sprite(tmp_path / "BIRD_RED.png")
    write_sprite(tmp_path / "BIRD_RED_BLINK.png")
    write_sprite(tmp_path / "BIRD_YELLOW.png")
    write_sprite(tmp_path / "PIGLETTE_SMALL_01.png")
    write_sprite(tmp_path / "PARTY_HAT_5.png")

    registry = SpriteRegistry(tmp_path)

    assert registry.count == 4
    assert len(registry.get("red")) == 2
    assert len(registry.get("yellow")) == 1
    assert len(registry.get("pig")) == 1
    assert registry.get("unknown") == ()
    assert "PARTY_HAT_5" in registry.ignored


def test_state_filter(tmp_path):
    write_sprite(tmp_path / "BIRD_RED.png")
    write_sprite(tmp_path / "BIRD_RED_BLINK.png")

    registry = SpriteRegistry(tmp_path)

    sprites = registry.get(
        "red",
        (SpriteState.IDLE,),
    )

    assert len(sprites) == 1
    assert sprites[0].name == "BIRD_RED"


def test_missing_species(tmp_path):
    write_sprite(tmp_path / "BIRD_RED.png")

    registry = SpriteRegistry(tmp_path)

    assert "red" not in registry.missing_species
    assert "white" in registry.missing_species
    assert "pig" in registry.missing_species


def test_memory_accounting(tmp_path):
    write_sprite(tmp_path / "BIRD_RED.png")

    registry = SpriteRegistry(tmp_path)

    assert registry.memory_bytes == 20 * 20 * 5


def test_nested_directories(tmp_path):
    directory = tmp_path / "atlas_1"
    directory.mkdir()

    write_sprite(directory / "BIRD_RED.png")

    registry = SpriteRegistry(tmp_path)

    assert registry.count == 1


def test_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        SpriteRegistry(tmp_path / "missing")


def test_empty_registry(tmp_path):
    registry = SpriteRegistry(tmp_path)

    assert registry.count == 0
    assert registry.memory_bytes == 0
    assert len(registry.missing_species) == 10
