from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from yeet.vision.components import connected_components
from yeet.vision.detectors.base import Detection
from yeet.vision.features import extract_features


@dataclass(frozen=True, slots=True)
class PigTemplateConfig:
    scales: tuple[float, ...] = (
        0.65,
        0.8,
        0.9,
        1.0,
        1.1,
        1.25,
        1.5,
        1.75,
        2.0,
    )

    threshold: float = 0.80
    min_green_fraction: float = 0.35
    overlap_threshold: float = 0.30
    candidates_per_template: int = 16

    def __post_init__(self):
        if not self.scales or any(
            not isfinite(value) or value <= 0 for value in self.scales
        ):
            raise ValueError("Invalid template scales")

        for value in (
            self.threshold,
            self.min_green_fraction,
            self.overlap_threshold,
        ):
            if not isfinite(value) or not 0 < value <= 1:
                raise ValueError("Invalid detection threshold")

        if (
            type(self.candidates_per_template) is not int
            or self.candidates_per_template <= 0
        ):
            raise ValueError("Invalid candidate budget")


@dataclass(frozen=True, slots=True)
class PigTemplate:
    gray: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True, slots=True)
class PigMatch:
    bbox: tuple[int, int, int, int]
    score: float
    green_fraction: float


def box_iou(first, second):
    ax, ay, aw, ah = first
    bx, by, bw, bh = second

    width = max(
        0,
        min(ax + aw, bx + bw) - max(ax, bx),
    )

    height = max(
        0,
        min(ay + ah, by + bh) - max(ay, by),
    )

    intersection = width * height

    union = aw * ah + bw * bh - intersection

    return intersection / union if union else 0.0


def suppress_matches(matches, threshold):
    accepted = []

    for match in sorted(
        matches,
        key=lambda item: item.score,
        reverse=True,
    ):
        if any(
            box_iou(match.bbox, previous.bbox) >= threshold for previous in accepted
        ):
            continue

        accepted.append(match)

    return tuple(accepted)


class PigTemplateDetector:
    def __init__(
        self,
        directory: Path,
        config: PigTemplateConfig | None = None,
    ):
        self.config = config or PigTemplateConfig()

        self.templates = []

        for path in sorted(directory.glob("pig_*.png")):
            if path.stem.endswith("_mask"):
                continue

            image = cv2.imread(str(path))

            mask = cv2.imread(
                str(path.with_name(f"{path.stem}_mask.png")),
                cv2.IMREAD_GRAYSCALE,
            )

            if image is None or mask is None:
                raise ValueError(f"Invalid template: {path}")

            if image.shape[:2] != mask.shape:
                raise ValueError("Template and mask size mismatch")

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )

            height, width = gray.shape

            for scale in self.config.scales:
                size = (
                    max(8, round(width * scale)),
                    max(8, round(height * scale)),
                )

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

                scaled_mask = (scaled_mask > 0).astype(np.uint8) * 255

                pixels = scaled_gray[scaled_mask > 0]

                if pixels.size < 20 or pixels.std() < 1:
                    continue

                self.templates.append(
                    PigTemplate(
                        gray=scaled_gray,
                        mask=scaled_mask,
                    )
                )

        if not self.templates:
            raise ValueError("No valid pig templates")

        self.templates = tuple(self.templates)

    def match_hsv(self, hsv):
        image = cv2.cvtColor(
            hsv,
            cv2.COLOR_HSV2BGR,
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        green = cv2.inRange(
            hsv,
            (30, 65, 70),
            (90, 255, 255),
        )

        points = cv2.findNonZero(green)

        if points is None:
            return ()

        gx, gy, gw, gh = cv2.boundingRect(points)

        padding_x = max(template.gray.shape[1] for template in self.templates)

        padding_y = max(template.gray.shape[0] for template in self.templates)

        x0 = max(0, gx - padding_x)
        y0 = max(0, gy - padding_y)

        x1 = min(gray.shape[1], gx + gw + padding_x)
        y1 = min(gray.shape[0], gy + gh + padding_y)

        gray = gray[y0:y1, x0:x1]
        green = green[y0:y1, x0:x1]

        height, width = gray.shape

        matches = []

        for template in self.templates:
            th, tw = template.gray.shape

            if th > height or tw > width:
                continue

            response = cv2.matchTemplate(
                gray,
                template.gray,
                cv2.TM_CCOEFF_NORMED,
            )

            response[~np.isfinite(response)] = -1

            response = np.clip(response, -1, 1)

            active = template.mask > 0

            active_count = int(active.sum())

            for _ in range(self.config.candidates_per_template):
                _, confidence, _, location = cv2.minMaxLoc(response)

                if confidence < 0.55:
                    break

                x, y = location

                region = green[
                    y : y + th,
                    x : x + tw,
                ]

                fraction = np.count_nonzero(region[active]) / active_count

                if fraction >= self.config.min_green_fraction:
                    patch = gray[y : y + th, x : x + tw]

                    verified = float(
                        cv2.matchTemplate(
                            patch,
                            template.gray,
                            cv2.TM_CCOEFF_NORMED,
                            mask=template.mask,
                        )[0, 0]
                    )

                    if isfinite(verified) and verified >= self.config.threshold:
                        matches.append(
                            PigMatch(
                                bbox=(x + x0, y + y0, tw, th),
                                score=min(1.0, verified),
                                green_fraction=float(fraction),
                            )
                        )

                rx = max(1, tw // 2)
                ry = max(1, th // 2)

                response[
                    max(0, y - ry) : y + ry + 1,
                    max(0, x - rx) : x + rx + 1,
                ] = -1

        return suppress_matches(
            matches,
            self.config.overlap_threshold,
        )

    def detect_hsv(self, hsv):
        matches = self.match_hsv(hsv)

        detections = []

        for match in matches:
            x, y, w, h = match.bbox

            mask = np.zeros(
                hsv.shape[:2],
                dtype=np.uint8,
            )

            cv2.ellipse(
                mask,
                (x + w // 2, y + h // 2),
                (
                    max(1, (w - 2) // 2),
                    max(1, (h - 2) // 2),
                ),
                0,
                0,
                360,
                255,
                -1,
            )

            components = connected_components(mask)

            if not components.components:
                continue

            component = max(
                components.components,
                key=lambda item: item.area,
            )

            features = extract_features(
                components,
                component,
            )

            detections.append(
                Detection(
                    kind="pig",
                    features=features,
                    score=match.score,
                )
            )

        return tuple(
            sorted(
                detections,
                key=lambda item: item.center,
            )
        )
