from dataclasses import dataclass

import cv2
import numpy as np

from yeet.vision.detectors.block_decomposition import (
    BlockDecomposer,
    RectangleRegion,
    largest_rectangle,
)
from yeet.vision.detectors.block_seams import (
    BlockSeamDetector,
    to_grayscale,
)
from yeet.vision.detectors.blocks import (
    BlockCandidate,
    BlockDetector,
    BlockShape,
)
from yeet.vision.detectors.material_filter import MaterialFilter
from yeet.vision.detectors.materials import MaterialDetector
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
)
from yeet.world.geometry import BoundingBox, Point


@dataclass(frozen=True, slots=True)
class BlockPipelineConfig:
    min_area: int = 60
    min_side: int = 4
    max_aspect_ratio: float = 20.0
    min_primitive_confidence: float = 0.80
    min_material_coverage: float = 0.75
    exclude_padding: int = 2
    remove_ground: bool = True
    refine_seams: bool = True
    max_blocks: int = 256

    def __post_init__(self):
        if self.min_area < 1:
            raise ValueError("Invalid minimum area")

        if self.min_side < 1:
            raise ValueError("Invalid minimum side")

        if self.max_aspect_ratio < 1:
            raise ValueError("Invalid aspect ratio")

        if not 0 < self.min_primitive_confidence <= 1:
            raise ValueError("Invalid primitive confidence")

        if not 0 < self.min_material_coverage <= 1:
            raise ValueError("Invalid material coverage")

        if self.exclude_padding < 0:
            raise ValueError("Invalid exclusion padding")

        if self.max_blocks < 1:
            raise ValueError("Invalid block limit")


@dataclass(frozen=True, slots=True)
class BlockPipelineResult:
    blocks: tuple[Block, ...]
    candidate_count: int
    primitive_count: int
    composite_count: int
    decomposed_count: int
    seam_count: int
    rejected_count: int


def suppress_entities(
    mask: np.ndarray,
    exclusions: tuple[BoundingBox, ...],
    padding: int,
) -> None:
    height, width = mask.shape

    for bbox in exclusions:
        x, y, w, h = bbox.as_tuple()

        x0 = max(0, x - padding)
        y0 = max(0, y - padding)

        x1 = min(width, x + w + padding)
        y1 = min(height, y + h + padding)

        if x0 < x1 and y0 < y1:
            mask[y0:y1, x0:x1] = 0


def suppress_ground(mask: np.ndarray) -> int | None:
    height, width = mask.shape

    coverage = np.count_nonzero(mask, axis=1) / width

    rows = np.flatnonzero((coverage >= 0.35) & (np.arange(height) >= height * 0.70))

    if rows.size == 0:
        return None

    top = int(rows[0])

    mask[top:] = 0

    return top


def extract_component(
    mask: np.ndarray,
    candidate: BlockCandidate,
) -> np.ndarray | None:
    x, y, width, height = candidate.bbox

    roi = mask[y : y + height, x : x + width]

    count, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        roi,
        8,
        cv2.CV_32S,
        cv2.CCL_DEFAULT,
    )

    matches = []

    for label in range(1, count):
        left, top, w, h, area = stats[label]

        if (
            left == 0
            and top == 0
            and w == width
            and h == height
            and area == candidate.pixel_area
        ):
            matches.append(label)

    if len(matches) != 1:
        return None

    return (labels == matches[0]).astype(np.uint8) * 255


class BlockPipeline:
    def __init__(
        self,
        config: BlockPipelineConfig | None = None,
    ) -> None:
        self.config = config or BlockPipelineConfig()

        self.material_detector = MaterialDetector()
        self.material_filter = MaterialFilter()
        self.block_detector = BlockDetector()
        self.decomposer = BlockDecomposer()
        self.seam_detector = BlockSeamDetector()

    def warmup(self) -> None:
        mask = np.full((16, 16), 255, dtype=np.uint8)

        largest_rectangle(mask)

    def valid_rectangle(
        self,
        region: RectangleRegion,
    ) -> bool:
        if region.area < self.config.min_area:
            return False

        if min(region.width, region.height) < self.config.min_side:
            return False

        return region.aspect_ratio <= self.config.max_aspect_ratio

    def rectangle_block(
        self,
        region: RectangleRegion,
        material: Material,
        entity_id: int,
        score: float,
    ) -> Block:
        rotation = 0.0 if region.width >= region.height else -90.0

        return Block(
            observation=EntityObservation(
                id=entity_id,
                center=Point(*region.center),
                bbox=BoundingBox(*region.bbox),
                score=score,
            ),
            material=material,
            shape=ObjectShape.RECTANGLE,
            rotation=rotation,
        )

    def primitive_block(
        self,
        candidate: BlockCandidate,
        entity_id: int,
    ) -> Block:
        shape = (
            ObjectShape.TRIANGLE
            if candidate.shape == BlockShape.TRIANGLE
            else ObjectShape.RECTANGLE
        )

        return Block(
            observation=EntityObservation(
                id=entity_id,
                center=Point(*candidate.center),
                bbox=BoundingBox(*candidate.bbox),
                score=candidate.confidence,
            ),
            material=candidate.material,
            shape=shape,
            rotation=candidate.rotation,
        )

    def detect(
        self,
        image: np.ndarray,
        *,
        hsv: np.ndarray | None = None,
        exclusions: tuple[BoundingBox, ...] = (),
        start_id: int = 1,
    ) -> BlockPipelineResult:
        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or image.size == 0
        ):
            raise ValueError("Expected nonempty uint8 BGR image")

        if start_id < 1:
            raise ValueError("Invalid starting entity ID")

        if hsv is not None and (hsv.shape != image.shape or hsv.dtype != np.uint8):
            raise ValueError("Invalid HSV image")

        segmentation = (
            self.material_detector.segment(image)
            if hsv is None
            else self.material_detector.segment_hsv(hsv)
        )

        materials = (
            Material.WOOD,
            Material.STONE,
            Material.ICE,
        )

        for material in materials:
            suppress_entities(
                segmentation.mask(material),
                exclusions,
                self.config.exclude_padding,
            )

        ground_top = None

        if self.config.remove_ground:
            ground_top = suppress_ground(segmentation.wood)

        if ground_top is not None:
            for material in materials:
                segmentation.mask(material)[ground_top:] = 0

        filtered = self.material_filter.apply(segmentation)

        for material in materials:
            suppress_entities(
                filtered.mask(material),
                exclusions,
                self.config.exclude_padding,
            )

            if ground_top is not None:
                filtered.mask(material)[ground_top:] = 0

        detections = self.block_detector.detect(filtered)
        gray = to_grayscale(image)

        blocks = []

        primitive_count = 0
        composite_count = 0
        decomposed_count = 0
        seam_count = 0
        rejected_count = 0

        for candidate in detections.candidates:
            if candidate.is_primitive:
                if (
                    candidate.confidence < self.config.min_primitive_confidence
                    or candidate.pixel_area < self.config.min_area
                    or candidate.height < self.config.min_side
                    or candidate.aspect_ratio > self.config.max_aspect_ratio
                ):
                    rejected_count += 1
                    continue

                blocks.append(
                    self.primitive_block(
                        candidate,
                        start_id + len(blocks),
                    )
                )

                primitive_count += 1
                continue

            if candidate.shape != BlockShape.COMPOSITE:
                rejected_count += 1
                continue

            composite_count += 1

            mask = filtered.mask(candidate.material)

            component = extract_component(
                mask,
                candidate,
            )

            if component is None:
                rejected_count += 1
                continue

            result = self.decomposer.decompose(
                component,
                offset=candidate.bbox[:2],
            )

            decomposed_count += len(result.rectangles)

            for rectangle in result.rectangles:
                if self.config.refine_seams:
                    refined = self.seam_detector.refine(
                        gray,
                        rectangle,
                    )

                    regions = refined.rectangles
                    seam_count += refined.split_count
                else:
                    regions = (rectangle,)

                for region in regions:
                    if not self.valid_rectangle(region):
                        rejected_count += 1
                        continue

                    x, y, width, height = region.bbox

                    patch = segmentation.mask(candidate.material)[
                        y : y + height, x : x + width
                    ]

                    coverage = np.count_nonzero(patch) / region.area

                    if coverage < self.config.min_material_coverage:
                        rejected_count += 1
                        continue

                    score = float(coverage * 0.80)

                    blocks.append(
                        self.rectangle_block(
                            region,
                            candidate.material,
                            start_id + len(blocks),
                            score,
                        )
                    )

        if len(blocks) > self.config.max_blocks:
            rejected_count += len(blocks) - self.config.max_blocks

            blocks = blocks[: self.config.max_blocks]

        return BlockPipelineResult(
            blocks=tuple(blocks),
            candidate_count=len(detections.candidates),
            primitive_count=primitive_count,
            composite_count=composite_count,
            decomposed_count=decomposed_count,
            seam_count=seam_count,
            rejected_count=rejected_count,
        )
