import cv2
import numpy as np
import pytest

from yeet.vision.block_pipeline import (
    BlockPipeline,
    BlockPipelineConfig,
    suppress_entities,
    suppress_ground,
)
from yeet.vision.detectors.block_decomposition import RectangleRegion
from yeet.world.entities import Material, ObjectShape
from yeet.world.geometry import BoundingBox


@pytest.fixture
def pipeline():
    return BlockPipeline()


@pytest.fixture
def hsv():
    return np.zeros(
        (240, 320, 3),
        dtype=np.uint8,
    )


def to_bgr(image):
    return cv2.cvtColor(
        image,
        cv2.COLOR_HSV2BGR,
    )


def test_empty_scene(pipeline, hsv):
    result = pipeline.detect(to_bgr(hsv))

    assert result.blocks == ()


@pytest.mark.parametrize(
    ("color", "material"),
    [
        ((18, 208, 208), Material.WOOD),
        ((105, 5, 148), Material.STONE),
        ((99, 114, 232), Material.ICE),
    ],
)
def test_single_block(
    pipeline,
    hsv,
    color,
    material,
):
    hsv[90:110, 150:210] = color

    result = pipeline.detect(
        to_bgr(hsv),
        hsv=hsv,
    )

    assert len(result.blocks) == 1

    block = result.blocks[0]

    assert block.material == material
    assert block.shape == ObjectShape.RECTANGLE
    assert block.bbox.as_tuple() == (150, 90, 60, 20)


def test_entity_exclusion(pipeline, hsv):
    hsv[90:110, 150:210] = (18, 208, 208)

    result = pipeline.detect(
        to_bgr(hsv),
        hsv=hsv,
        exclusions=(BoundingBox(150, 90, 60, 20),),
    )

    assert result.blocks == ()


def test_unrelated_block_retained(pipeline, hsv):
    hsv[90:110, 150:210] = (18, 208, 208)
    hsv[130:150, 230:290] = (18, 208, 208)

    result = pipeline.detect(
        to_bgr(hsv),
        hsv=hsv,
        exclusions=(BoundingBox(150, 90, 60, 20),),
    )

    assert len(result.blocks) == 1

    assert result.blocks[0].bbox.as_tuple() == (230, 130, 60, 20)


def test_unique_entity_ids(pipeline, hsv):
    hsv[80:100, 150:210] = (18, 208, 208)
    hsv[130:150, 230:290] = (105, 5, 148)

    result = pipeline.detect(
        to_bgr(hsv),
        hsv=hsv,
        start_id=20,
    )

    ids = [block.id for block in result.blocks]

    assert ids == [20, 21]


def test_shared_hsv_equivalence(pipeline, hsv):
    hsv[90:110, 150:210] = (18, 208, 208)

    image = to_bgr(hsv)

    shared = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    expected = pipeline.detect(image)

    actual = pipeline.detect(
        image,
        hsv=shared,
    )

    assert expected == actual


def test_large_sky_removed(pipeline, hsv):
    hsv[:120] = (99, 114, 232)

    hsv[150:170, 200:240] = (99, 114, 232)

    result = pipeline.detect(
        to_bgr(hsv),
        hsv=hsv,
    )

    assert len(result.blocks) == 1

    assert result.blocks[0].material == Material.ICE


def test_ground_removed(pipeline, hsv):
    hsv[190:210] = (18, 208, 208)

    hsv[130:150, 200:250] = (18, 208, 208)

    result = pipeline.detect(
        to_bgr(hsv),
        hsv=hsv,
    )

    assert len(result.blocks) == 1

    assert result.blocks[0].bbox.as_tuple() == (200, 130, 50, 20)


def test_composite_decomposition(pipeline, hsv):
    hsv[80:160, 150:160] = (18, 208, 208)
    hsv[80:160, 210:220] = (18, 208, 208)
    hsv[80:90, 150:220] = (18, 208, 208)
    hsv[150:160, 150:220] = (18, 208, 208)

    result = pipeline.detect(
        to_bgr(hsv),
        hsv=hsv,
    )

    assert result.composite_count == 1
    assert result.decomposed_count == 4
    assert len(result.blocks) == 4

    assert all(block.material == Material.WOOD for block in result.blocks)


def test_entity_suppression_clipping():
    mask = np.full((100, 100), 255, dtype=np.uint8)

    suppress_entities(
        mask,
        (BoundingBox(0, 0, 10, 10),),
        padding=5,
    )

    assert not np.any(mask[:15, :15])

    assert mask[15, 15] == 255


def test_ground_boundary():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[80:90, :] = 255

    assert suppress_ground(mask) == 80

    assert not np.any(mask)


def test_no_ground_boundary():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[80:90, 40:50] = 255

    assert suppress_ground(mask) is None

    assert np.count_nonzero(mask) == 100


def test_rectangle_validation(pipeline):
    assert pipeline.valid_rectangle(RectangleRegion(0, 0, 50, 10))

    assert not pipeline.valid_rectangle(RectangleRegion(0, 0, 50, 1))

    assert not pipeline.valid_rectangle(RectangleRegion(0, 0, 4, 4))


def test_block_limit(hsv):
    pipeline = BlockPipeline(BlockPipelineConfig(max_blocks=1))

    hsv[80:100, 150:210] = (18, 208, 208)
    hsv[130:150, 230:290] = (18, 208, 208)

    result = pipeline.detect(
        to_bgr(hsv),
        hsv=hsv,
    )

    assert len(result.blocks) == 1


def test_inputs_unchanged(pipeline, hsv):
    hsv[90:110, 150:210] = (18, 208, 208)

    image = to_bgr(hsv)

    original_image = image.copy()
    original_hsv = hsv.copy()

    pipeline.detect(image, hsv=hsv)

    np.testing.assert_array_equal(
        image,
        original_image,
    )

    np.testing.assert_array_equal(
        hsv,
        original_hsv,
    )


def test_deterministic_detection(pipeline, hsv):
    hsv[90:110, 150:210] = (18, 208, 208)

    image = to_bgr(hsv)

    first = pipeline.detect(image, hsv=hsv)
    second = pipeline.detect(image, hsv=hsv)

    assert first == second


def test_warmup(pipeline):
    pipeline.warmup()


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 4), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.float32),
        np.zeros((0, 0, 3), dtype=np.uint8),
    ],
)
def test_invalid_image(pipeline, image):
    with pytest.raises(ValueError):
        pipeline.detect(image)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_area": 0},
        {"min_side": 0},
        {"max_aspect_ratio": 0.5},
        {"min_primitive_confidence": 0},
        {"min_material_coverage": 1.1},
        {"exclude_padding": -1},
        {"max_blocks": 0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        BlockPipelineConfig(**kwargs)
