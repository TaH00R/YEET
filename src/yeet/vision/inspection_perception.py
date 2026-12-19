from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from yeet.vision.detectors.candidate_pigs import (
    CandidatePigConfig,
    CandidatePigDetector,
)
from yeet.vision.detectors.entity_verification import (
    EntityVerifier,
    VerifiedEntity,
    make_candidate,
)
from yeet.vision.detectors.hybrid_pigs import merge_detections
from yeet.vision.detectors.pigs import PigDetector
from yeet.vision.detectors.sprite_pigs import SpritePigDetector
from yeet.vision.detectors.sprite_search_bands import view_search_sizes


@dataclass(frozen=True, slots=True)
class InspectionSearchConfig:
    tile_size: int = 256
    tile_overlap: int = 96
    min_green_pixels: int = 24
    top_exclusion: float = 0.13
    max_regions: int = 64

    def __post_init__(self):
        if not 0 <= self.tile_overlap < self.tile_size:
            raise ValueError("Invalid tile overlap")

        if self.min_green_pixels <= 0:
            raise ValueError("Invalid green pixel threshold")

        if not 0 <= self.top_exclusion < 1:
            raise ValueError("Invalid top exclusion")

        if self.max_regions <= 0:
            raise ValueError("Invalid region budget")


@dataclass(frozen=True, slots=True)
class InspectionPerceptionStats:
    raw_candidates: int = 0
    verified_pigs: int = 0
    rejected_candidates: int = 0
    color_candidates: int = 0
    sprite_candidates: int = 0
    search_regions: int = 0
    sprite_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0


def tile_positions(
    start: int,
    end: int,
    size: int,
    stride: int,
) -> tuple[int, ...]:
    if end - start <= size:
        return (start,)

    positions = list(range(start, end - size + 1, stride))

    last = end - size

    if positions[-1] != last:
        positions.append(last)

    return tuple(positions)


def build_inspection_regions(
    hsv: np.ndarray,
    config: InspectionSearchConfig | None = None,
) -> tuple[tuple[int, int, int, int], ...]:
    config = config or InspectionSearchConfig()

    height, width = hsv.shape[:2]

    top = round(height * config.top_exclusion)

    green = cv2.inRange(
        hsv,
        (30, 45, 45),
        (90, 255, 255),
    )

    green[:top] = 0

    integral = cv2.integral((green > 0).astype(np.uint8))

    stride = config.tile_size - config.tile_overlap

    xs = tile_positions(
        0,
        width,
        config.tile_size,
        stride,
    )

    ys = tile_positions(
        top,
        height,
        config.tile_size,
        stride,
    )

    regions = []

    for y in ys:
        for x in xs:
            x1 = min(width, x + config.tile_size)
            y1 = min(height, y + config.tile_size)

            count = int(
                integral[y1, x1] - integral[y, x1] - integral[y1, x] + integral[y, x]
            )

            if count < config.min_green_pixels:
                continue

            area = (x1 - x) * (y1 - y)

            density = count / area

            regions.append(
                (
                    density,
                    (x, y, x1 - x, y1 - y),
                )
            )

    regions.sort(key=lambda item: (-item[0], item[1]))

    return tuple(bbox for _, bbox in regions[: config.max_regions])


class InspectionPigPerception:
    def __init__(
        self,
        verifier: EntityVerifier,
        sprite_detector: SpritePigDetector | None = None,
        search_config: InspectionSearchConfig | None = None,
    ) -> None:
        self.verifier = verifier
        self.sprite_detector = sprite_detector
        self.search_config = search_config or InspectionSearchConfig()

        self.detector = CandidatePigDetector(
            baseline=PigDetector(),
            config=CandidatePigConfig(
                relaxed_enabled=True,
                cache_enabled=True,
                sprite_recovery_enabled=False,
            ),
        )

        self.last_stats = InspectionPerceptionStats()
        self.last_verification = None

    def detect(
        self,
        image: np.ndarray,
        *,
        view_scale: float | None = None,
    ) -> tuple[VerifiedEntity, ...]:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected uint8 BGR image")

        started = perf_counter()

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV,
        )

        height = image.shape[0]
        top = round(height * self.search_config.top_exclusion)

        result = self.detector.detect_hsv(hsv)

        color_candidates = tuple(
            detection for detection in result.detections if detection.bbox[1] >= top
        )

        regions = ()
        sprite_candidates = ()
        sprite_ms = 0.0

        if self.sprite_detector is not None:
            regions = build_inspection_regions(
                hsv,
                self.search_config,
            )

            sprite_started = perf_counter()

            sprite_candidates = (
                self.sprite_detector.detect_regions(hsv, regions)
                if view_scale is None
                else self.sprite_detector.detect_regions(
                    hsv,
                    regions,
                    min_extent=view_search_sizes(
                        self.sprite_detector.config.sizes,
                        overview_min_extent=24.0 * image.shape[1] / 1920.0,
                        view_scale=view_scale,
                    )[0],
                )
            )

            sprite_ms = (perf_counter() - sprite_started) * 1000

        detections = merge_detections(
            color_candidates,
            sprite_candidates,
        )

        candidates = tuple(make_candidate(detection) for detection in detections)

        verification_started = perf_counter()

        verification = self.verifier.verify(
            image,
            candidates,
        )

        verification_ms = (perf_counter() - verification_started) * 1000

        self.last_verification = verification

        pigs = verification.pigs

        self.last_stats = InspectionPerceptionStats(
            raw_candidates=len(candidates),
            verified_pigs=len(pigs),
            rejected_candidates=len(verification.rejected),
            color_candidates=len(color_candidates),
            sprite_candidates=len(sprite_candidates),
            search_regions=len(regions),
            sprite_ms=sprite_ms,
            verification_ms=verification_ms,
            total_ms=(perf_counter() - started) * 1000,
        )

        return pigs
