import cv2
import numpy as np
import pytest

from yeet.vision.detectors.optimized_appearance import (
    HISTOGRAM_SIZE,
    OptimizedAppearanceClassifier,
    ShortlistConfig,
    normalized_histogram,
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


@pytest.fixture
def registry(tmp_path):
    for name, colour in COLOURS.items():
        image = np.zeros(
            (40, 40, 4),
            dtype=np.uint8,
        )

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

        assert cv2.imwrite(
            str(tmp_path / f"{name}.png"),
            image,
        )

    return SpriteRegistry(tmp_path)


@pytest.fixture
def classifier(registry):
    return OptimizedAppearanceClassifier(registry)


def render(sprite):
    frame = np.full(
        (120, 160, 3),
        (170, 190, 210),
        dtype=np.uint8,
    )

    x, y = 50, 40

    w, h = sprite.width, sprite.height

    region = frame[
        y : y + h,
        x : x + w,
    ]

    region[sprite.mask > 0] = sprite.image[sprite.mask > 0]

    return frame, (x, y, w, h)


def test_histogram_shape():
    image = np.zeros(
        (20, 20, 3),
        dtype=np.uint8,
    )

    descriptor = normalized_histogram(image)

    assert descriptor.shape == (HISTOGRAM_SIZE,)


def test_histogram_normalization():
    image = np.full(
        (20, 20, 3),
        (20, 30, 220),
        dtype=np.uint8,
    )

    descriptor = normalized_histogram(image)

    assert np.isclose(
        np.sum(descriptor**2),
        1.0,
    )


def test_masked_background_independence():
    image = np.full(
        (30, 30, 3),
        (20, 30, 220),
        dtype=np.uint8,
    )

    mask = np.zeros(
        (30, 30),
        dtype=np.uint8,
    )

    mask[10:20, 10:20] = 255

    first = normalized_histogram(
        image,
        mask,
    )

    image[mask == 0] = (0, 255, 0)

    second = normalized_histogram(
        image,
        mask,
    )

    assert np.array_equal(first, second)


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
def test_species_retention(
    registry,
    classifier,
    species,
):
    image, bbox = render(registry.get(species)[0])

    shortlist = classifier.shortlist(
        image,
        bbox,
    )

    assert species in shortlist.species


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
def test_optimized_recognition(
    registry,
    classifier,
    species,
):
    image, bbox = render(registry.get(species)[0])

    result = classifier.classify(
        image,
        bbox,
    )

    assert result.accepted
    assert result.species == species


def test_shortlist_budget(registry, classifier):
    image, bbox = render(registry.get("red")[0])

    result = classifier.shortlist(
        image,
        bbox,
    )

    assert len(result.species) <= 4
    assert result.count <= 8
    assert result.count < result.total_templates


def test_comparison_reduction(registry, classifier):
    image, bbox = render(registry.get("red")[0])

    reference = classifier.reference.classify(
        image,
        bbox,
    )

    optimized = classifier.classify(
        image,
        bbox,
    )

    assert optimized.comparisons < reference.comparisons
    assert optimized.species == reference.species


def test_species_restriction(registry, classifier):
    image, bbox = render(registry.get("pig")[0])

    result = classifier.classify(
        image,
        bbox,
        species=("pig",),
    )

    assert result.shortlist.species == ("pig",)
    assert result.species == "pig"


def test_empty_species(registry, classifier):
    image, bbox = render(registry.get("red")[0])

    result = classifier.classify(
        image,
        bbox,
        species=(),
    )

    assert result.shortlist.count == 0
    assert result.comparisons == 0
    assert not result.accepted


def test_deterministic_shortlist(registry, classifier):
    image, bbox = render(registry.get("red")[0])

    assert classifier.shortlist(
        image,
        bbox,
    ) == classifier.shortlist(
        image,
        bbox,
    )


def test_input_unchanged(registry, classifier):
    image, bbox = render(registry.get("red")[0])

    original = image.copy()

    classifier.classify(image, bbox)

    assert np.array_equal(image, original)


def test_full_budget_equivalence(registry):
    classifier = OptimizedAppearanceClassifier(
        registry,
        shortlist_config=ShortlistConfig(
            species_limit=10,
            templates_per_species=100,
        ),
    )

    image, bbox = render(registry.get("red")[0])

    reference = classifier.reference.classify(
        image,
        bbox,
    )

    optimized = classifier.classify(
        image,
        bbox,
    )

    assert optimized.appearance == reference


@pytest.mark.parametrize(
    "kwargs",
    [
        {"species_limit": 0},
        {"templates_per_species": 0},
        {"aspect_weight": -1},
        {"crop_fractions": ()},
        {"crop_fractions": (0.0,)},
        {"crop_fractions": (1.5,)},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ShortlistConfig(**kwargs)
