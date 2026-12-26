from dataclasses import dataclass, replace
from itertools import product
from math import isfinite, sqrt

import cv2
import numpy as np
from numba import njit

from yeet.vision.detectors.adaptive_slingshot import wood_mask


@dataclass(frozen=True, slots=True)
class SlingshotRefinementConfig:
    scale_radius: int = 10
    scale_step: float = 0.01
    horizontal_radius: int = 4
    vertical_radius: int = 8
    error_cap: int = 40
    maximum_error: float = 20.0
    anchor_x: float = 0.5
    anchor_y: float = -0.15

    def __post_init__(self):
        for value in (
            self.scale_radius,
            self.horizontal_radius,
            self.vertical_radius,
        ):
            if type(value) is not int or value < 0:
                raise ValueError("Invalid refinement radius")

        if not isfinite(self.scale_step) or self.scale_step <= 0:
            raise ValueError("Invalid refinement step")

        if type(self.error_cap) is not int or not 0 < self.error_cap <= 255:
            raise ValueError("Invalid error cap")

        if not 0 < self.maximum_error <= self.error_cap:
            raise ValueError("Invalid maximum error")

        if not (isfinite(self.anchor_x) and isfinite(self.anchor_y)):
            raise ValueError("Invalid anchor")


@njit(cache=True, nogil=True)
def capped_template_error(image, template, mask, x0, x1, y0, y1, cap):
    height, width = mask.shape
    active = 0

    for row in range(height):
        for column in range(width):
            active += mask[row, column] > 0

    best_error = np.inf
    best_x = -1
    best_y = -1

    if active == 0:
        return best_error, best_x, best_y

    for y in range(max(0, y0), min(image.shape[0] - height, y1) + 1):
        for x in range(max(0, x0), min(image.shape[1] - width, x1) + 1):
            total = 0

            for row in range(height):
                for column in range(width):
                    if mask[row, column] == 0:
                        continue

                    error = 0

                    for channel in range(3):
                        difference = abs(
                            np.int64(image[y + row, x + column, channel])
                            - np.int64(template[row, column, channel])
                        )
                        error = max(error, difference)

                    total += min(error, cap)

            mean = total / active

            if mean < best_error:
                best_error = mean
                best_x = x
                best_y = y

    return best_error, best_x, best_y


OVERSAMPLING = 4
OUTLINE = 2
PADDING = 3
NEIGHBOURS = tuple(step for step in product((-1, 0, 1), repeat=3) if any(step))


@njit(cache=True, nogil=True)
def rendered_error(image, wood, colors, coverage, outline, x0, x1, y0, y1, cap):
    height, width = coverage.shape
    best = np.inf
    best_x = best_y = 0

    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            total = 0.0
            count = 0

            for row in range(height):
                for column in range(width):
                    inside = coverage[row, column] > 0.5

                    if not inside and not outline[row, column]:
                        continue

                    count += 1
                    image_row = y + row
                    image_column = x + column

                    if not (
                        0 <= image_row < image.shape[0]
                        and 0 <= image_column < image.shape[1]
                    ):
                        total += cap
                        continue

                    if not inside:
                        total += cap * wood[image_row, image_column]
                        continue

                    error = 0.0

                    for channel in range(3):
                        error = max(
                            error,
                            abs(
                                float(image[image_row, image_column, channel])
                                - colors[row, column, channel]
                            ),
                        )

                    total += min(error, cap)

            if count and total / count < best:
                best = total / count
                best_x, best_y = x, y

    return best, best_x, best_y


class RefinedSlingshotDetector:
    def __init__(self, template, detector, config=None):
        self.template = template
        self.mask = wood_mask(template)
        self.detector = detector
        self.config = config or SlingshotRefinementConfig()

        wood = self.mask > 0
        pocket = (
            ~wood
            & np.logical_or.accumulate(wood, axis=1)
            & np.logical_or.accumulate(wood[:, ::-1], axis=1)[:, ::-1]
        )
        size = (template.shape[1] * OVERSAMPLING, template.shape[0] * OVERSAMPLING)

        self.layers = tuple(
            cv2.resize(layer.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
            for layer in (template, wood, pocket)
        )

    def render(self, scale, fx, fy):
        height, width = self.mask.shape
        size = (
            int(np.ceil(width * scale)) + 2 * PADDING,
            int(np.ceil(height * scale)) + 2 * PADDING,
        )
        ratio = scale / OVERSAMPLING
        shift = (ratio - 1) / 2 + PADDING
        matrix = np.array([[ratio, 0, shift + fx], [0, ratio, shift + fy]])
        sigma = max(1e-3, 0.5 * OVERSAMPLING * sqrt(max(0.0, 1 / scale**2 - 1)))

        colors, coverage, pocket = (
            cv2.warpAffine(
                cv2.GaussianBlur(layer, (0, 0), sigma),
                matrix,
                size,
                flags=cv2.INTER_LINEAR,
                borderMode=mode,
            )
            for layer, mode in zip(
                self.layers,
                (cv2.BORDER_REPLICATE, cv2.BORDER_CONSTANT, cv2.BORDER_CONSTANT),
                strict=True,
            )
        )

        kernel = np.ones((2 * OUTLINE + 1, 2 * OUTLINE + 1), np.uint8)
        near = cv2.dilate((coverage > 0.05).astype(np.uint8), kernel) > 0
        outline = near & (coverage <= 0.05) & (pocket <= 0.05)

        return colors, coverage, outline

    def fit(self, image, wood, scales, center, top):
        config = self.config
        width = self.mask.shape[1]

        def error_at(scale, x, y, horizontal=0, vertical=0):
            left = x - width * scale / 2
            column, row = int(np.floor(left)), int(np.floor(y))

            error, best_x, best_y = rendered_error(
                image,
                wood,
                *self.render(scale, left - column, y - row),
                column - PADDING - horizontal,
                column - PADDING + horizontal,
                row - PADDING - vertical,
                row - PADDING + vertical,
                config.error_cap,
            )

            return (
                error,
                scale,
                x + best_x + PADDING - column,
                y + best_y + PADDING - row,
            )

        best = min(
            error_at(
                scale, center, top, config.horizontal_radius, config.vertical_radius
            )
            for scale in scales
        )
        scale_step, step = config.scale_step, 0.5

        while step > 0.05:
            _, scale, x, y = best
            candidate = min(
                error_at(scale + ds * scale_step, x + dx * step, y + dy * step)
                for ds, dx, dy in NEIGHBOURS
            )

            if candidate[0] < best[0] - 1e-9:
                best = candidate
            else:
                scale_step /= 2
                step /= 2

        return best

    def detect(self, image):
        detection = self.detector.detect(image)

        if detection is None:
            return None

        return self.refine(image, detection)

    def refine(self, image, detection):
        config = self.config
        x, y, width, _ = detection.bbox
        native_height, native_width = self.mask.shape

        if not self.mask.any():
            return detection

        scales = np.array(
            [
                scale
                for index in range(-config.scale_radius, config.scale_radius + 1)
                if (scale := detection.scale + index * config.scale_step) > 0
            ]
        )

        reach = round(native_height * scales[-1]) + 4 * config.vertical_radius
        x0 = max(0, x - native_width)
        y0 = max(0, y - 4 * config.vertical_radius)
        region = image[y0 : y + reach, x0 : x + width + native_width]

        error, scale, center, top = self.fit(
            region,
            (wood_mask(region) > 0).astype(np.float32),
            scales,
            x + width / 2 - x0,
            float(y - y0),
        )

        if error > config.maximum_error:
            return detection

        center += x0
        top += y0
        size = (round(native_width * scale), round(native_height * scale))
        left = center - native_width * scale / 2

        anchor = (
            float(left + native_width * scale * config.anchor_x),
            float(top + native_height * scale * config.anchor_y),
        )

        if not (0 <= anchor[0] < image.shape[1] and 0 <= anchor[1] < image.shape[0]):
            return detection

        return replace(
            detection,
            bbox=(round(left), round(top), *size),
            anchor=anchor,
            scale=round(float(scale), 4),
        )
