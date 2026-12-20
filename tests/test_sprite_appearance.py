import cv2
import numpy as np
import pytest

from yeet.vision.detectors.sprite_appearance import (
    AppearanceConfig,
    SpriteAppearanceClassifier,
)
from yeet.vision.sprite_registry import SpriteRegistry

COLOURS = {
    "BIRD_RED": (20, 30, 220),
    "BIRD_YELLOW": (20, 220, 230),
    "BIRD_BLUE": (220, 120, 30),
    "BIRD_GREY": (25, 25, 25),
    "BIRD_GREEN": (235, 235, 235),
    "BIRD_BOOMERANG": (30, 180, 40),
    "BIRD_BIG_BROTHER": (50, 20, 120),
    "BIRD_PUFFER_1": (20, 120, 240),
    "BIRD_PINK": (180, 80, 240),
    "PIGLETTE_SMALL_01": (80, 220, 100),
}


def make_sprite(path, colour):
    image = np.zeros((40, 40, 4), dtype=np.uint8)

    cv2.circle(
        image,
        (20, 20),
        17,
        (*colour, 255),
        -1,
    )

    cv2.circle(
        image,
        (15, 15),
        5,
        (255, 255, 255, 255),
        -1,
    )

    cv2.circle(
        image,
        (17, 15),
        2,
        (0, 0, 0, 255),
        -1,
    )

    assert cv2.imwrite(str(path), image)


@pytest.fixture
def registry(tmp_path):
    for name, colour in COLOURS.items():
        make_sprite(
            tmp_path / f"{name}.png",
            colour,
        )

    return SpriteRegistry(tmp_path)


@pytest.fixture
def classifier(registry):
    return SpriteAppearanceClassifier(registry)


def render_sprite(
    sprite,
    scale=1.0,
    background=(170, 190, 210),
):
    frame = np.full(
        (160, 200, 3),
        background,
        dtype=np.uint8,
    )

    width = round(sprite.width * scale)
    height = round(sprite.height * scale)

    image = cv2.resize(
        sprite.image,
        (width, height),
    )

    mask = cv2.resize(
        sprite.mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )

    x, y = 60, 50

    region = frame[
        y : y + height,
        x : x + width,
    ]

    region[mask > 0] = image[mask > 0]

    return frame, (x, y, width, height)


@pytest.mark.parametrize(
    "species",
    [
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
    ],
)
def test_exact_recognition(
    registry,
    classifier,
    species,
):
    sprite = registry.get(species)[0]

    image, bbox = render_sprite(sprite)

    result = classifier.classify(image, bbox)

    assert result.accepted
    assert result.species == species
    assert result.best is not None
    assert result.best.score > 0.99


@pytest.mark.parametrize(
    "scale",
    [0.5, 0.75, 1.0, 1.5, 2.0],
)
def test_scale_invariance(
    registry,
    classifier,
    scale,
):
    sprite = registry.get("red")[0]

    image, bbox = render_sprite(
        sprite,
        scale=scale,
    )

    result = classifier.classify(image, bbox)

    assert result.accepted
    assert result.species == "red"


@pytest.mark.parametrize(
    "background",
    [
        (0, 0, 0),
        (255, 255, 255),
        (40, 180, 40),
        (230, 170, 100),
    ],
)
def test_background_independence(
    registry,
    classifier,
    background,
):
    sprite = registry.get("yellow")[0]

    image, bbox = render_sprite(
        sprite,
        background=background,
    )

    result = classifier.classify(image, bbox)

    assert result.accepted
    assert result.species == "yellow"


def test_incomplete_bbox(registry, classifier):
    sprite = registry.get("red")[0]

    image, bbox = render_sprite(sprite)

    x, y, w, h = bbox

    result = classifier.classify(
        image,
        (x + 3, y + 3, w - 6, h - 6),
    )

    assert result.accepted
    assert result.species == "red"


def test_species_restriction(registry, classifier):
    sprite = registry.get("pig")[0]

    image, bbox = render_sprite(sprite)

    result = classifier.classify(
        image,
        bbox,
        species=("pig",),
    )

    assert result.accepted
    assert result.species == "pig"


def test_empty_species_selection(registry, classifier):
    image, bbox = render_sprite(registry.get("red")[0])

    result = classifier.classify(
        image,
        bbox,
        species=(),
    )

    assert not result.accepted
    assert result.species == "unknown"
    assert result.comparisons == 0


def test_cache_reuse(registry, classifier):
    image, bbox = render_sprite(registry.get("red")[0])

    first = classifier.classify(image, bbox)

    before = classifier.cache_info()

    second = classifier.classify(image, bbox)

    after = classifier.cache_info()

    assert first == second
    assert after.hits > before.hits


def test_cache_clear(registry, classifier):
    image, bbox = render_sprite(registry.get("red")[0])

    classifier.classify(image, bbox)

    classifier.clear_cache()

    assert classifier.cache_info().currsize == 0


def test_input_unchanged(registry, classifier):
    image, bbox = render_sprite(registry.get("red")[0])

    original = image.copy()

    classifier.classify(image, bbox)

    assert np.array_equal(image, original)


def test_ambiguous_match(tmp_path):
    colour = (20, 30, 220)

    make_sprite(
        tmp_path / "BIRD_RED.png",
        colour,
    )

    make_sprite(
        tmp_path / "BIRD_YELLOW.png",
        colour,
    )

    registry = SpriteRegistry(tmp_path)

    classifier = SpriteAppearanceClassifier(registry)

    image, bbox = render_sprite(registry.get("red")[0])

    result = classifier.classify(image, bbox)

    assert not result.accepted
    assert result.margin < 0.025


def test_reject_noise(classifier):
    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        (160, 200, 3),
        dtype=np.uint8,
    )

    result = classifier.classify(
        image,
        (60, 50, 35, 35),
    )

    assert not result.accepted


@pytest.mark.parametrize(
    "bbox",
    [
        (-1, 0, 10, 10),
        (0, 0, 0, 10),
        (0, 0, 10, -1),
        (190, 150, 20, 20),
    ],
)
def test_invalid_bbox(classifier, bbox):
    image = np.zeros(
        (160, 200, 3),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        classifier.classify(image, bbox)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scales": ()},
        {"scales": (0.0,)},
        {"padding": -1.0},
        {"min_score": 1.5},
        {"min_margin": -0.1},
        {"min_size": 0},
        {"max_size": 1},
        {"cache_size": 0},
        {"min_candidate_overlap": 1.5},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        AppearanceConfig(**kwargs)


@pytest.mark.parametrize(
    "scale",
    (0.75, 1.0, 1.25),
)
def test_scene_calibrated_recognition(
    registry,
    classifier,
    scale,
):
    sprite = registry.get("red")[0]

    image, bbox = render_sprite(
        sprite,
        scale=scale,
    )

    result = classifier.classify(
        image,
        bbox,
        physical_scale=scale,
    )

    assert result.accepted
    assert result.species == "red"
    assert result.best.score > 0.95
