import cv2
import numpy as np
import pytest

from yeet.vision.digits import (
    DigitConfig,
    DigitRecognizer,
)
from yeet.vision.score_segmentation import normalize_glyph


def make_digit(digit):
    image = np.zeros(
        (70, 60),
        dtype=np.uint8,
    )

    cv2.putText(
        image,
        str(digit),
        (5, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.8,
        255,
        3,
        cv2.LINE_8,
    )

    return normalize_glyph(image)


@pytest.fixture
def templates():
    return {digit: (make_digit(digit),) for digit in range(10)}


@pytest.fixture
def recognizer(templates):
    return DigitRecognizer(templates)


@pytest.mark.parametrize("digit", range(10))
def test_exact_recognition(recognizer, digit):
    result = recognizer.recognize(make_digit(digit))

    assert result.digit == digit
    assert result.similarity == 1
    assert result.valid


def test_complete_bank(recognizer):
    assert recognizer.complete
    assert recognizer.missing_digits == ()


def test_missing_digits(templates):
    del templates[4]
    del templates[8]

    recognizer = DigitRecognizer(templates)

    assert not recognizer.complete
    assert recognizer.missing_digits == (4, 8)


def test_empty_glyph(recognizer):
    result = recognizer.recognize(
        np.zeros(
            (36, 24),
            dtype=np.uint8,
        )
    )

    assert result.digit is None
    assert result.reason == "empty_glyph"


def test_low_similarity(recognizer):
    image = np.full(
        (36, 24),
        255,
        dtype=np.uint8,
    )

    result = recognizer.recognize(image)

    assert result.digit is None
    assert result.reason == "low_similarity"


def test_ambiguity():
    image = make_digit(3)

    recognizer = DigitRecognizer(
        {
            3: (image,),
            8: (image,),
        }
    )

    result = recognizer.recognize(image)

    assert result.digit is None
    assert result.margin == 0
    assert result.reason == "ambiguous"


def test_same_class_templates():
    image = make_digit(1)

    recognizer = DigitRecognizer(
        {
            1: (image, image, image),
            8: (make_digit(8),),
        }
    )

    result = recognizer.recognize(image)

    assert result.digit == 1


def test_shifted_glyph(recognizer):
    image = make_digit(5)

    shifted = np.zeros_like(image)
    shifted[:, 1:] = image[:, :-1]

    result = recognizer.recognize(shifted)

    assert result.digit == 5
    assert result.similarity == 1


def test_insufficient_classes():
    with pytest.raises(ValueError):
        DigitRecognizer({1: (make_digit(1),)})


@pytest.mark.parametrize("digit", [-1, 10, True])
def test_invalid_label(digit):
    with pytest.raises(ValueError):
        DigitRecognizer(
            {
                digit: (make_digit(1),),
                3: (make_digit(3),),
            }
        )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((36, 24), dtype=np.uint8),
        np.ones((36, 24), dtype=np.float32),
    ],
)
def test_invalid_template(image):
    with pytest.raises(ValueError):
        DigitRecognizer(
            {
                1: (image,),
                3: (make_digit(3),),
            }
        )


def test_template_immutable(templates):
    recognizer = DigitRecognizer(templates)

    assert not recognizer.templates[0][0].flags.writeable

    templates[0][0][:] = 0

    assert recognizer.templates[0][0].any()


def test_directory_loading(tmp_path):
    for digit in (1, 5):
        directory = tmp_path / str(digit)
        directory.mkdir()

        assert cv2.imwrite(
            str(directory / "sample.png"),
            make_digit(digit),
        )

    recognizer = DigitRecognizer.from_directory(tmp_path)

    assert recognizer.recognize(make_digit(5)).digit == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_similarity": 0},
        {"min_similarity": 1.1},
        {"min_similarity": float("nan")},
        {"min_margin": -1},
        {"min_margin": 1.1},
        {"min_margin": float("inf")},
        {"max_shift": -1},
        {"max_shift": 1.5},
        {"max_shift": True},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        DigitConfig(**kwargs)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.ones((36, 24), dtype=np.float32),
    ],
)
def test_invalid_glyph(recognizer, image):
    with pytest.raises(ValueError):
        recognizer.recognize(image)
