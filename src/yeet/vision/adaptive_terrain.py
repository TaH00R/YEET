from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from yeet.vision.terrain import (
    TerrainSegmentationResult,
    validate_image,
)
from yeet.world.geometry import Point
from yeet.world.terrain import (
    TerrainMap,
    TerrainRegion,
    validate_mask,
)


@dataclass(frozen=True, slots=True)
class AdaptiveTerrainConfig:
    processing_width: int = 640
    maximum_hole_fraction: float = 0.01

    clusters: int = 5

    seed_bottom_fraction: float = 0.08
    seed_top_fraction: float = 0.18
    seed_side_margin: float = 0.15

    minimum_color_distance: float = 12.0
    maximum_color_distance: float = 45.0

    minimum_cluster_fraction: float = 0.02

    opening_size: int = 3
    closing_size: int = 7

    grabcut_iterations: int = 2

    minimum_component_area: int = 100
    bottom_anchor_rows: int = 5

    minimum_coverage: float = 0.02
    maximum_coverage: float = 0.65

    minimum_profile_coverage: float = 0.65

    contour_epsilon: float = 2.0

    def __post_init__(self) -> None:
        for value in (
            self.processing_width,
            self.clusters,
            self.minimum_component_area,
            self.bottom_anchor_rows,
        ):
            if type(value) is not int:
                raise TypeError("Invalid integer parameter")

            if value <= 0:
                raise ValueError("Invalid positive parameter")

        for value in (
            self.opening_size,
            self.closing_size,
        ):
            if type(value) is not int:
                raise TypeError("Invalid kernel type")

            if value < 0 or (value > 0 and value % 2 == 0):
                raise ValueError("Invalid kernel size")

        for value in (
            self.seed_bottom_fraction,
            self.seed_top_fraction,
            self.seed_side_margin,
            self.minimum_cluster_fraction,
            self.minimum_coverage,
            self.maximum_coverage,
            self.minimum_profile_coverage,
        ):
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("Invalid fraction")

        if not 0.0 < self.seed_bottom_fraction < 0.5:
            raise ValueError("Invalid bottom seed")

        if not 0.0 < self.seed_top_fraction < 0.5:
            raise ValueError("Invalid top seed")

        if self.seed_side_margin >= 0.5:
            raise ValueError("Invalid side margin")

        if self.minimum_coverage >= self.maximum_coverage:
            raise ValueError("Invalid coverage bounds")

        if not (
            isfinite(self.minimum_color_distance)
            and isfinite(self.maximum_color_distance)
            and 0.0 < self.minimum_color_distance <= self.maximum_color_distance
        ):
            raise ValueError("Invalid color distances")

        if type(self.grabcut_iterations) is not int:
            raise TypeError("Invalid iteration type")

        if self.grabcut_iterations < 0:
            raise ValueError("Invalid iteration count")

        if not (isfinite(self.contour_epsilon) and self.contour_epsilon >= 0.0):
            raise ValueError("Invalid contour epsilon")


DEFAULT_ADAPTIVE_CONFIG = AdaptiveTerrainConfig()


@dataclass(frozen=True, slots=True)
class LearnedPalette:
    centers: tuple[tuple[float, float, float], ...]
    distances: tuple[float, ...]
    sample_count: int


@dataclass(frozen=True, slots=True)
class AdaptiveDiagnostics:
    palette: LearnedPalette

    coverage: float
    profile_coverage: float

    refinement_applied: bool
    reliable: bool

    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AdaptiveTerrainResult:
    segmentation: TerrainSegmentationResult
    diagnostics: AdaptiveDiagnostics

    @property
    def terrain(self) -> TerrainMap:
        return self.segmentation.terrain

    @property
    def candidate_pixels(self) -> int:
        return self.segmentation.candidate_pixels

    @property
    def cleaned_pixels(self) -> int:
        return self.segmentation.cleaned_pixels

    @property
    def accepted_components(self) -> int:
        return self.segmentation.accepted_components

    @property
    def rejected_components(self) -> int:
        return self.segmentation.rejected_components


def learn_palette(
    lab: np.ndarray,
    config: AdaptiveTerrainConfig = DEFAULT_ADAPTIVE_CONFIG,
    exclusion: np.ndarray | None = None,
) -> LearnedPalette:
    height, width = lab.shape[:2]

    bottom = max(
        1,
        round(height * config.seed_bottom_fraction),
    )

    margin = round(width * config.seed_side_margin)

    seed = lab[
        height - bottom :,
        margin : width - margin,
    ]

    if exclusion is None:
        samples = seed.reshape(-1, 3)
    else:
        allowed = (
            exclusion[
                height - bottom :,
                margin : width - margin,
            ]
            == 0
        )

        samples = seed[allowed]

    if samples.size == 0:
        raise ValueError("No ground samples available")

    step = max(
        1,
        len(samples) // 12000,
    )

    samples = np.ascontiguousarray(
        samples[::step],
        dtype=np.float32,
    )

    unique = np.unique(
        samples,
        axis=0,
    )

    cluster_count = min(
        config.clusters,
        len(samples),
        len(unique),
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.1,
    )

    _, labels, centers = cv2.kmeans(
        samples,
        cluster_count,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )

    labels = labels.reshape(-1)

    counts = np.bincount(
        labels,
        minlength=cluster_count,
    )

    order = np.argsort(counts)[::-1]

    learned_centers = []
    learned_distances = []

    for index in order:
        fraction = counts[index] / len(samples)

        if fraction < config.minimum_cluster_fraction and learned_centers:
            continue

        cluster = samples[labels == index]

        if not len(cluster):
            continue

        center = centers[index]

        distances = np.linalg.norm(
            cluster - center,
            axis=1,
        )

        tolerance = float(np.percentile(distances, 95)) + 8.0

        tolerance = float(
            np.clip(
                tolerance,
                config.minimum_color_distance,
                config.maximum_color_distance,
            )
        )

        learned_centers.append(tuple(float(value) for value in center))

        learned_distances.append(tolerance)

    return LearnedPalette(
        centers=tuple(learned_centers),
        distances=tuple(learned_distances),
        sample_count=len(samples),
    )


def palette_distance(
    lab: np.ndarray,
    palette: LearnedPalette,
) -> np.ndarray:
    values = lab.astype(np.float32)

    distance = np.full(
        lab.shape[:2],
        np.inf,
        dtype=np.float32,
    )

    for center, tolerance in zip(
        palette.centers,
        palette.distances,
        strict=True,
    ):
        difference = values - np.asarray(center, dtype=np.float32)

        squared = np.sum(
            difference * difference,
            axis=2,
        )

        normalized = squared / (tolerance * tolerance)

        np.minimum(
            distance,
            normalized,
            out=distance,
        )

    return distance


def clean_adaptive_mask(
    mask: np.ndarray,
    config: AdaptiveTerrainConfig,
) -> np.ndarray:
    result = (
        np.asarray(
            mask != 0,
            dtype=np.uint8,
        )
        * 255
    )

    for operation, size in (
        (cv2.MORPH_OPEN, config.opening_size),
        (cv2.MORPH_CLOSE, config.closing_size),
    ):
        if not size:
            continue

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (size, size),
        )

        result = cv2.morphologyEx(
            result,
            operation,
            kernel,
        )

    return result


def bottom_components(
    mask: np.ndarray,
    minimum_area: int,
    anchor_rows: int,
) -> tuple[np.ndarray, int, int]:
    binary = np.asarray(
        mask != 0,
        dtype=np.uint8,
    )

    total, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )

    anchored = np.unique(labels[-anchor_rows:, :])

    lookup = np.zeros(
        total,
        dtype=np.uint8,
    )

    accepted = 0

    for label in anchored:
        if label == 0:
            continue

        area = stats[
            label,
            cv2.CC_STAT_AREA,
        ]

        if area < minimum_area:
            continue

        lookup[label] = 1
        accepted += 1

    return (
        lookup[labels],
        accepted,
        total - 1 - accepted,
    )


def refine_grabcut(
    image: np.ndarray,
    initial: np.ndarray,
    distance: np.ndarray,
    config: AdaptiveTerrainConfig,
    exclusion: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    if config.grabcut_iterations == 0:
        return initial, False

    height, width = initial.shape

    if not np.any(initial):
        return initial, False

    if np.all(initial):
        return initial, False

    mask = np.full(
        initial.shape,
        cv2.GC_PR_BGD,
        dtype=np.uint8,
    )

    mask[distance <= 2.25] = cv2.GC_PR_FGD
    mask[initial != 0] = cv2.GC_PR_FGD

    top = max(
        1,
        round(height * config.seed_top_fraction),
    )

    bottom = max(
        1,
        round(height * config.seed_bottom_fraction),
    )

    margin = round(width * config.seed_side_margin)

    top_background = initial[:top, :] == 0

    mask[:top, :][top_background] = cv2.GC_BGD

    seed_region = mask[
        height - bottom :,
        margin : width - margin,
    ]

    seed_distance = distance[
        height - bottom :,
        margin : width - margin,
    ]

    seed_initial = initial[
        height - bottom :,
        margin : width - margin,
    ]

    seed_region[(seed_distance <= 1.0) & (seed_initial != 0)] = cv2.GC_FGD

    if exclusion is not None:
        mask[exclusion != 0] = cv2.GC_BGD

    if not np.any(mask == cv2.GC_FGD):
        return initial, False

    if not np.any(mask == cv2.GC_BGD):
        return initial, False

    background_model = np.zeros(
        (1, 65),
        dtype=np.float64,
    )

    foreground_model = np.zeros(
        (1, 65),
        dtype=np.float64,
    )

    try:
        cv2.grabCut(
            image,
            mask,
            None,
            background_model,
            foreground_model,
            config.grabcut_iterations,
            cv2.GC_INIT_WITH_MASK,
        )
    except cv2.error:
        return initial, False

    result = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)

    return result.astype(np.uint8), True


def fill_enclosed_holes(
    mask: np.ndarray,
    maximum_fraction: float = 0.01,
) -> np.ndarray:
    validate_mask(mask)

    if not (isfinite(maximum_fraction) and 0.0 <= maximum_fraction <= 1.0):
        raise ValueError("Invalid hole fraction")

    result = np.asarray(
        mask != 0,
        dtype=np.uint8,
    )

    background = 1 - result

    total, labels, stats, _ = cv2.connectedComponentsWithStats(
        background,
        connectivity=4,
    )

    border_labels = set()

    for border in (
        labels[0, :],
        labels[-1, :],
        labels[:, 0],
        labels[:, -1],
    ):
        border_labels.update(np.unique(border).tolist())

    maximum_area = round(mask.size * maximum_fraction)

    lookup = np.zeros(
        total,
        dtype=np.uint8,
    )

    for label in range(1, total):
        if label in border_labels:
            continue

        area = int(stats[label, cv2.CC_STAT_AREA])

        if area <= maximum_area:
            lookup[label] = 1

    return np.maximum(
        result,
        lookup[labels],
    )


def extract_regions(
    mask: np.ndarray,
    epsilon: float,
) -> tuple[TerrainRegion, ...]:
    total, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    regions = []

    for label in range(1, total):
        x = int(stats[label, cv2.CC_STAT_LEFT])

        y = int(stats[label, cv2.CC_STAT_TOP])

        width = int(stats[label, cv2.CC_STAT_WIDTH])

        height = int(stats[label, cv2.CC_STAT_HEIGHT])

        component = (
            np.asarray(
                labels[y : y + height, x : x + width] == label,
                dtype=np.uint8,
            )
            * 255
        )

        contours, _ = cv2.findContours(
            component,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        contour = ()

        if contours:
            largest = max(
                contours,
                key=cv2.contourArea,
            )

            polygon = cv2.approxPolyDP(
                largest,
                epsilon,
                True,
            )

            contour = tuple(
                Point(
                    float(px + x),
                    float(py + y),
                )
                for px, py in polygon.reshape(-1, 2)
            )

        regions.append(
            TerrainRegion(
                id=len(regions) + 1,
                area=int(stats[label, cv2.CC_STAT_AREA]),
                ground_connected=True,
                contour=contour,
            )
        )

    return tuple(regions)


class AdaptiveTerrainSegmenter:
    def __init__(
        self,
        config: AdaptiveTerrainConfig = DEFAULT_ADAPTIVE_CONFIG,
    ) -> None:
        self.config = config

    def reconstruct(
        self,
        image: np.ndarray,
        exclusion_mask: np.ndarray | None = None,
    ) -> AdaptiveTerrainResult:
        validate_image(image)

        height, width = image.shape[:2]

        if exclusion_mask is not None:
            validate_mask(exclusion_mask)

            if exclusion_mask.shape != image.shape[:2]:
                raise ValueError("Exclusion mask shape mismatch")

        target_width = min(
            width,
            self.config.processing_width,
        )

        target_height = max(
            1,
            round(height * target_width / width),
        )

        scale = target_width / width

        working = cv2.resize(
            image,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

        exclusion = None

        if exclusion_mask is not None:
            exclusion = cv2.resize(
                np.asarray(
                    exclusion_mask != 0,
                    dtype=np.uint8,
                ),
                (target_width, target_height),
                interpolation=cv2.INTER_NEAREST,
            )

        lab = cv2.cvtColor(
            working,
            cv2.COLOR_RGB2LAB,
        )

        palette = learn_palette(
            lab,
            self.config,
            exclusion,
        )

        distance = palette_distance(
            lab,
            palette,
        )

        candidate = np.asarray(
            distance <= 1.0,
            dtype=np.uint8,
        )

        if exclusion is not None:
            candidate[exclusion != 0] = 0

        cleaned = clean_adaptive_mask(
            candidate,
            self.config,
        )

        if exclusion is not None:
            cleaned[exclusion != 0] = 0

        minimum_area = max(
            1,
            round(self.config.minimum_component_area * scale * scale),
        )

        anchor_rows = max(
            1,
            round(self.config.bottom_anchor_rows * scale),
        )

        initial, _, _ = bottom_components(
            cleaned,
            minimum_area,
            anchor_rows,
        )

        refined, refinement_applied = refine_grabcut(
            working,
            initial,
            distance,
            self.config,
            exclusion,
        )

        combined = np.maximum(
            initial,
            refined,
        )

        cleaned_refined = clean_adaptive_mask(
            combined,
            self.config,
        )

        if exclusion is not None:
            cleaned_refined[exclusion != 0] = 0

        occupancy, _, _ = bottom_components(
            cleaned_refined,
            minimum_area,
            anchor_rows,
        )

        full_mask = cv2.resize(
            occupancy,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        if exclusion_mask is not None:
            full_mask[exclusion_mask != 0] = 0

        full_mask, accepted, rejected = bottom_components(
            full_mask,
            self.config.minimum_component_area,
            self.config.bottom_anchor_rows,
        )

        full_mask = fill_enclosed_holes(
            full_mask,
            self.config.maximum_hole_fraction,
        )

        if exclusion_mask is not None:
            full_mask[exclusion_mask != 0] = 0

        regions = extract_regions(
            full_mask,
            self.config.contour_epsilon,
        )

        terrain = TerrainMap(
            mask=full_mask,
            ground_mask=full_mask,
            regions=regions,
        )

        profile_coverage = (
            sum(value is not None for value in terrain.ground_profile) / width
        )

        warnings = []

        if terrain.coverage < self.config.minimum_coverage:
            warnings.append("Insufficient terrain coverage")

        if terrain.coverage > self.config.maximum_coverage:
            warnings.append("Excessive terrain coverage")

        if profile_coverage < self.config.minimum_profile_coverage:
            warnings.append("Incomplete ground profile")

        if not accepted:
            warnings.append("No anchored terrain regions")

        candidate_full = cv2.resize(
            candidate,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        cleaned_full = cv2.resize(
            cleaned,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        segmentation = TerrainSegmentationResult(
            terrain=terrain,
            candidate_pixels=int(np.count_nonzero(candidate_full)),
            cleaned_pixels=int(np.count_nonzero(cleaned_full)),
            accepted_components=accepted,
            rejected_components=rejected,
        )

        diagnostics = AdaptiveDiagnostics(
            palette=palette,
            coverage=terrain.coverage,
            profile_coverage=profile_coverage,
            refinement_applied=refinement_applied,
            reliable=not warnings,
            warnings=tuple(warnings),
        )

        return AdaptiveTerrainResult(
            segmentation=segmentation,
            diagnostics=diagnostics,
        )
