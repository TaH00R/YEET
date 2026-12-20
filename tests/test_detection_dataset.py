import numpy as np
import pytest
from PIL import Image

from scripts.generate_detection_dataset import (
    extract_annotations,
    generate_patch,
    transform_sprite,
)
from yeet.vision.sprite_registry import SPECIES


def make_sprite():
    return Image.new(
        "RGBA",
        (40, 40),
        (230, 40, 50, 255),
    )


def make_bank():
    return {kind: [(kind, make_sprite())] for kind in SPECIES}


def test_visible_bbox():
    owner = np.full((100, 100), -1, dtype=np.int16)
    owner[20:40, 30:50] = 0

    objects = [
        {
            "kind": "red",
            "source_sprite": "test",
            "area": 400,
        }
    ]

    annotations = extract_annotations(owner, objects)

    assert annotations[0]["bbox"] == [30, 20, 20, 20]
    assert annotations[0]["visibility"] == 1.0


def test_occluded_bbox():
    owner = np.full((100, 100), -1, dtype=np.int16)
    owner[20:40, 30:40] = 0

    objects = [
        {
            "kind": "red",
            "source_sprite": "test",
            "area": 400,
        }
    ]

    annotations = extract_annotations(owner, objects)

    assert annotations[0]["bbox"] == [30, 20, 10, 20]
    assert annotations[0]["visibility"] == 0.5


def test_excessive_occlusion():
    owner = np.full((100, 100), -1, dtype=np.int16)
    owner[20:25, 30:40] = 0

    objects = [
        {
            "kind": "red",
            "source_sprite": "test",
            "area": 400,
        }
    ]

    with pytest.raises(RuntimeError):
        extract_annotations(owner, objects)


def test_transform_determinism():
    first = transform_sprite(
        make_sprite(),
        np.random.default_rng(42),
    )

    second = transform_sprite(
        make_sprite(),
        np.random.default_rng(42),
    )

    assert first is not None
    assert second is not None
    assert first.size == second.size
    assert first.tobytes() == second.tobytes()


def test_patch_determinism():
    background = Image.new("RGB", (384, 384), (100, 150, 200))
    bank = make_bank()

    first_image, first_annotations = generate_patch(
        bank,
        background,
        384,
        np.random.default_rng(42),
    )

    second_image, second_annotations = generate_patch(
        bank,
        background,
        384,
        np.random.default_rng(42),
    )

    assert first_image.tobytes() == second_image.tobytes()
    assert first_annotations == second_annotations


@pytest.mark.parametrize("seed", range(100))
def test_patch_annotation_geometry(seed):
    background = Image.new("RGB", (384, 384), (100, 150, 200))

    image, annotations = generate_patch(
        make_bank(),
        background,
        384,
        np.random.default_rng(seed),
    )

    assert image.size == (384, 384)

    for entity in annotations:
        x, y, w, h = entity["bbox"]

        assert entity["kind"] in SPECIES
        assert x >= 0
        assert y >= 0
        assert w > 0
        assert h > 0
        assert x + w <= 384
        assert y + h <= 384
        assert 0.45 <= entity["visibility"] <= 1.0
