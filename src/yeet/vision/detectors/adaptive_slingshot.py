from dataclasses import dataclass
from math import hypot, isfinite

import cv2
import numpy as np

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.detectors.slingshot import SlingshotDetection
from yeet.vision.morphology import clean_mask
from yeet.vision.segmentation import HSVRange, threshold_hsv

WOOD = HSVRange(
    hue_min=5,
    hue_max=35,
    saturation_min=65,
    value_min=25,
)


@dataclass(frozen=True, slots=True)
class AdaptiveSlingshotConfig:
    scales: tuple[float, ...] = (
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
        1.1,
        1.2,
        1.3,
    )
    search_roi: tuple[float, float, float, float] = (
        0.20,
        0.30,
        0.36,
        0.85,
    )
    silhouette_threshold: float = 0.60
    masked_threshold: float = 0.50
    ambiguity_margin: float = 0.03
    anchor_x: float = 0.5
    anchor_y: float = -0.15
    global_fallback: bool = True
    candidates_per_scale: int = 3
    fork_occlusion_coverage: float = 0.87
    stem_support_coverage: float = 0.80

    def __post_init__(self) -> None:
        if not self.scales or any(
            not isfinite(scale) or scale <= 0 for scale in self.scales
        ):
            raise ValueError("Invalid scales")

        for threshold in (
            self.silhouette_threshold,
            self.masked_threshold,
            self.fork_occlusion_coverage,
            self.stem_support_coverage,
        ):
            if not 0 < threshold <= 1:
                raise ValueError("Invalid threshold")

        if not 0 <= self.ambiguity_margin < 1:
            raise ValueError("Invalid ambiguity margin")

        x0, y0, x1, y1 = self.search_roi

        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Invalid search region")

        if not (isfinite(self.anchor_x) and isfinite(self.anchor_y)):
            raise ValueError("Invalid anchor")

        if type(self.candidates_per_scale) is not int or self.candidates_per_scale < 2:
            raise ValueError("Invalid candidate count")


@dataclass(frozen=True, slots=True)
class AdaptiveTemplate:
    scale: float
    gray: np.ndarray
    mask: np.ndarray
    binary: np.ndarray
    area: float


def wood_mask(image: np.ndarray) -> np.ndarray:
    hsv = bgr_to_hsv_opencv(image)

    return clean_mask(
        threshold_hsv(hsv, WOOD),
        opening_size=1,
        closing_size=3,
    )


def rectangular_sums(
    integral: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    if (
        width <= 0
        or height <= 0
        or width >= integral.shape[1]
        or height >= integral.shape[0]
    ):
        raise ValueError("Invalid rectangle dimensions")

    return (
        integral[height:, width:]
        - integral[:-height, width:]
        - integral[height:, :-width]
        + integral[:-height, :-width]
    )


def silhouette_response(
    binary: np.ndarray,
    integral: np.ndarray,
    template: AdaptiveTemplate,
) -> np.ndarray:
    height, width = template.binary.shape

    intersection = cv2.matchTemplate(
        binary,
        template.binary,
        cv2.TM_CCORR,
    )

    foreground = rectangular_sums(
        integral,
        width,
        height,
    )

    intersection = np.maximum(
        np.rint(intersection),
        0,
    )

    intersection = np.minimum(
        intersection,
        np.minimum(foreground, template.area),
    )

    union = np.maximum(
        foreground + template.area - intersection,
        1,
    )

    return (intersection / union).astype(np.float32)


def same_location(
    first: SlingshotDetection,
    second: SlingshotDetection,
) -> bool:
    distance = hypot(
        first.anchor[0] - second.anchor[0],
        first.anchor[1] - second.anchor[1],
    )

    radius = (
        max(
            first.bbox[2],
            second.bbox[2],
        )
        * 0.75
    )

    return distance <= radius


def select_candidate(
    candidates: list[SlingshotDetection],
    threshold: float,
    ambiguity_margin: float,
) -> SlingshotDetection | None:
    if not candidates:
        return None

    ordered = sorted(
        candidates,
        key=lambda candidate: candidate.score,
        reverse=True,
    )

    best = ordered[0]

    if best.score < threshold:
        return None

    for alternative in ordered[1:]:
        if same_location(best, alternative):
            continue

        if best.score - alternative.score < ambiguity_margin:
            return None

        break

    return best


def silhouette_coverage(binary, template, x, y):
    height, width = template.binary.shape
    region = binary[y : y + height, x : x + width]

    if x < 0 or y < 0 or region.shape != template.binary.shape:
        return None

    middle = height // 2
    covered = region * template.binary
    coverage = []

    for rows in (slice(None, middle), slice(middle, None)):
        area = float(template.binary[rows].sum())

        if area <= 0:
            return None

        coverage.append(float(covered[rows].sum()) / area)

    return tuple(coverage)


def resolve_occluded_scale(
    best,
    candidates,
    binary,
    templates,
    offset,
    config,
):
    lookup = {template.scale: template for template in templates}
    selected = best

    for candidate in candidates:
        if (
            candidate.scale <= selected.scale
            or best.score - candidate.score > config.ambiguity_margin
            or not same_location(best, candidate)
        ):
            continue

        coverage = silhouette_coverage(
            binary,
            lookup[candidate.scale],
            candidate.bbox[0] - offset[0],
            candidate.bbox[1] - offset[1],
        )

        if coverage is None:
            continue

        fork, stem = coverage

        if (
            fork < config.fork_occlusion_coverage
            and stem >= config.stem_support_coverage
        ):
            selected = candidate

    return selected


class AdaptiveSlingshotDetector:
    def __init__(
        self,
        template: np.ndarray,
        config: AdaptiveSlingshotConfig | None = None,
    ) -> None:
        self.config = config if config is not None else AdaptiveSlingshotConfig()

        self._validate_image(template)

        gray = cv2.cvtColor(
            template,
            cv2.COLOR_BGR2GRAY,
        )

        mask = wood_mask(template)

        height, width = gray.shape

        templates = []
        dimensions = set()

        for scale in self.config.scales:
            size = (
                max(1, round(width * scale)),
                max(1, round(height * scale)),
            )

            if size in dimensions:
                continue

            dimensions.add(size)

            scaled_gray = cv2.resize(
                gray,
                size,
                interpolation=(cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR),
            )

            scaled_mask = cv2.resize(
                mask,
                size,
                interpolation=cv2.INTER_NEAREST,
            )

            binary = (scaled_mask > 0).astype(np.float32)

            area = float(binary.sum())

            if not 0 < area < binary.size:
                continue

            if np.std(scaled_gray[scaled_mask > 0]) < 1e-6:
                continue

            templates.append(
                AdaptiveTemplate(
                    scale=scale,
                    gray=scaled_gray,
                    mask=scaled_mask,
                    binary=binary,
                    area=area,
                )
            )

        if not templates:
            raise ValueError("No valid slingshot templates")

        self.templates = tuple(templates)

    @staticmethod
    def _validate_image(
        image: np.ndarray,
    ) -> None:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or image.size == 0
        ):
            raise ValueError("Expected a nonempty uint8 BGR image")

    def _extract_candidates(
        self,
        response: np.ndarray,
        template: AdaptiveTemplate,
        offset: tuple[int, int],
        method: str,
        frame_size: tuple[int, int],
    ) -> list[SlingshotDetection]:
        response[~np.isfinite(response)] = -np.inf

        candidates = []

        height, width = template.binary.shape
        frame_width, frame_height = frame_size

        radius = max(
            2,
            round(width * 0.75),
        )

        for _ in range(self.config.candidates_per_scale):
            _, score, _, location = cv2.minMaxLoc(response)

            if not isfinite(score):
                break

            px, py = location

            x = px + offset[0]
            y = py + offset[1]

            anchor = (
                x + width * self.config.anchor_x,
                y + height * self.config.anchor_y,
            )

            x0 = max(0, px - radius)
            y0 = max(0, py - radius)

            response[
                y0 : py + radius + 1,
                x0 : px + radius + 1,
            ] = -np.inf

            if not (0 <= anchor[0] < frame_width and 0 <= anchor[1] < frame_height):
                continue

            candidates.append(
                SlingshotDetection(
                    bbox=(x, y, width, height),
                    anchor=anchor,
                    score=float(np.clip(score, -1, 1)),
                    scale=template.scale,
                    method=method,
                )
            )

        return candidates

    def _search(
        self,
        image: np.ndarray,
        roi: tuple[float, float, float, float],
        global_search: bool,
    ) -> SlingshotDetection | None:
        frame_height, frame_width = image.shape[:2]

        x0 = round(roi[0] * frame_width)
        y0 = round(roi[1] * frame_height)
        x1 = round(roi[2] * frame_width)
        y1 = round(roi[3] * frame_height)

        region = image[y0:y1, x0:x1]

        if region.size == 0:
            return None

        binary = (wood_mask(region) > 0).astype(np.float32)

        integral = cv2.integral(
            binary,
            sdepth=cv2.CV_64F,
        )

        candidates = []

        valid_templates = [
            template
            for template in self.templates
            if (
                template.gray.shape[0] <= region.shape[0]
                and template.gray.shape[1] <= region.shape[1]
            )
        ]

        suffix = "_global" if global_search else ""

        for template in valid_templates:
            response = silhouette_response(
                binary,
                integral,
                template,
            )

            candidates.extend(
                self._extract_candidates(
                    response,
                    template,
                    (x0, y0),
                    f"silhouette{suffix}",
                    (frame_width, frame_height),
                )
            )

        best = select_candidate(
            candidates,
            self.config.silhouette_threshold,
            self.config.ambiguity_margin,
        )

        if best is not None:
            return resolve_occluded_scale(
                best,
                candidates,
                binary,
                valid_templates,
                (x0, y0),
                self.config,
            )

        gray = cv2.cvtColor(
            region,
            cv2.COLOR_BGR2GRAY,
        )

        candidates = []

        for template in valid_templates:
            response = cv2.matchTemplate(
                gray,
                template.gray,
                cv2.TM_CCOEFF_NORMED,
                mask=template.mask,
            )

            candidates.extend(
                self._extract_candidates(
                    response,
                    template,
                    (x0, y0),
                    f"masked{suffix}",
                    (frame_width, frame_height),
                )
            )

        return select_candidate(
            candidates,
            self.config.masked_threshold,
            self.config.ambiguity_margin,
        )

    def detect(
        self,
        image: np.ndarray,
    ) -> SlingshotDetection | None:
        self._validate_image(image)

        result = self._search(
            image,
            self.config.search_roi,
            global_search=False,
        )

        if result is not None:
            return result

        if not self.config.global_fallback:
            return None

        return self._search(
            image,
            (0.0, 0.0, 1.0, 1.0),
            global_search=True,
        )
