import cv2
import numpy as np
import pytest

from yeet.vision.detectors.fast_appearance import (
    FastAppearanceClassifier,
    FastAppearanceConfig,
    best_masked_match,
    overlap_bounds,
    quantize_extent,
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
    return FastAppearanceClassifier(registry)


def render(
    sprite,
    scale=1.0,
    background=(170, 190, 210),
):
    frame = np.full(
        (160, 200, 3),
        background,
        dtype=np.uint8,
    )

    w = round(sprite.width * scale)
    h = round(sprite.height * scale)

    image = cv2.resize(
        sprite.image,
        (w, h),
    )

    mask = cv2.resize(
        sprite.mask,
        (w, h),
        interpolation=cv2.INTER_NEAREST,
    )

    x, y = 60, 50

    region = frame[
        y : y + h,
        x : x + w,
    ]

    region[mask > 0] = image[mask > 0]

    return frame, (x, y, w, h)


@pytest.mark.parametrize(
    ("value", "quantum", "expected"),
    [
        (31, 2, 32),
        (30, 2, 30),
        (33, 4, 32),
        (1, 4, 4),
    ],
)
def test_quantization(
    value,
    quantum,
    expected,
):
    assert (
        quantize_extent(
            value,
            quantum,
        )
        == expected
    )


def test_overlap_bounds():
    assert overlap_bounds(
        10,
        10,
        10,
        40,
        5,
    ) == (5, 16)


def test_impossible_overlap():
    assert overlap_bounds(
        10,
        10,
        10,
        40,
        11,
    ) == (0, 0)


def test_exact_masked_match():
    image = np.zeros(
        (60, 60, 3),
        dtype=np.uint8,
    )

    template = np.full(
        (10, 10, 3),
        (20, 30, 220),
        dtype=np.uint8,
    )

    mask = np.full(
        (10, 10),
        255,
        dtype=np.uint8,
    )

    image[20:30, 25:35] = template

    result = best_masked_match(
        image,
        template,
        mask,
        (25, 20, 10, 10),
        0.5,
    )

    assert result is not None

    score, location = result

    assert score > 0.999
    assert location == (25, 20)


def test_oversized_template():
    image = np.zeros(
        (10, 10, 3),
        dtype=np.uint8,
    )

    template = np.zeros(
        (20, 20, 3),
        dtype=np.uint8,
    )

    mask = np.full(
        (20, 20),
        255,
        dtype=np.uint8,
    )

    assert (
        best_masked_match(
            image,
            template,
            mask,
            (0, 0, 10, 10),
            0.5,
        )
        is None
    )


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
def test_recognition(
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


@pytest.mark.parametrize(
    "scale",
    [0.5, 0.75, 1.0, 1.5, 2.0],
)
def test_scaled_recognition(
    registry,
    classifier,
    scale,
):
    image, bbox = render(
        registry.get("red")[0],
        scale,
    )

    result = classifier.classify(
        image,
        bbox,
    )

    assert result.species == "red"


def test_localization_jitter(
    registry,
    classifier,
):
    image, bbox = render(registry.get("yellow")[0])

    x, y, w, h = bbox

    result = classifier.classify(
        image,
        (x + 3, y - 2, w, h),
    )

    assert result.species == "yellow"


def test_noise_rejection(classifier):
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


def test_cache_reuse(
    registry,
    classifier,
):
    image, bbox = render(registry.get("red")[0])

    first = classifier.classify(
        image,
        bbox,
    )

    before = classifier.cache_info()

    second = classifier.classify(
        image,
        bbox,
    )

    after = classifier.cache_info()

    assert first == second
    assert after.hits > before.hits


def test_cache_clear(
    registry,
    classifier,
):
    image, bbox = render(registry.get("red")[0])

    classifier.classify(image, bbox)
    classifier.clear_cache()

    assert classifier.cache_info().currsize == 0


def test_adaptive_expansion(registry):
    classifier = FastAppearanceClassifier(
        registry,
        FastAppearanceConfig(
            strong_score=1.0,
            strong_margin=1.0,
        ),
    )

    image, bbox = render(registry.get("red")[0])

    result = classifier.classify(
        image,
        bbox,
    )

    assert result.expanded


def test_empty_selection(
    registry,
    classifier,
):
    image, bbox = render(registry.get("red")[0])

    result = classifier.classify(
        image,
        bbox,
        species=(),
    )

    assert not result.accepted
    assert result.comparisons == 0


def test_comparison_accounting(
    registry,
    classifier,
):
    image, bbox = render(registry.get("red")[0])

    result = classifier.classify(
        image,
        bbox,
    )

    assert result.comparisons == (result.coarse_comparisons + result.fine_comparisons)

    assert result.appearance.comparisons == result.comparisons


def test_input_unchanged(
    registry,
    classifier,
):
    image, bbox = render(registry.get("red")[0])

    original = image.copy()

    classifier.classify(image, bbox)

    assert np.array_equal(
        image,
        original,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"coarse_extent": 0},
        {"scales": ()},
        {"scales": (-1.0,)},
        {"padding": -1.0},
        {"min_score": 1.5},
        {"strong_score": 0.1},
        {"initial_species": 0},
        {"expanded_species": 1},
        {"initial_templates": 0},
        {"expanded_templates": 1},
        {"scale_quantum": 0},
        {"fine_radius": -1},
        {"cache_size": 0},
        {"min_overlap": 1.5},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        FastAppearanceConfig(**kwargs)
