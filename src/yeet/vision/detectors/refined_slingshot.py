from dataclasses import dataclass, replace
from math import isfinite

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


class RefinedSlingshotDetector:
    def __init__(self, template, detector, config=None):
        self.template = template
        self.mask = wood_mask(template)
        self.detector = detector
        self.config = config or SlingshotRefinementConfig()

    def detect(self, image):
        detection = self.detector.detect(image)

        if detection is None:
            return None

        return self.refine(image, detection)

    def refine(self, image, detection):
        config = self.config
        x, y, width, _ = detection.bbox
        native_height, native_width = self.mask.shape

        best_error = float("inf")
        best = None

        for index in range(-config.scale_radius, config.scale_radius + 1):
            scale = detection.scale + index * config.scale_step

            if scale <= 0:
                continue

            size = (
                max(1, round(native_width * scale)),
                max(1, round(native_height * scale)),
            )

            template = cv2.resize(self.template, size, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(self.mask, size, interpolation=cv2.INTER_NEAREST)
            left = round(x + width / 2 - size[0] / 2)

            error, best_x, best_y = capped_template_error(
                image,
                template,
                mask,
                left - config.horizontal_radius,
                left + config.horizontal_radius,
                y - config.vertical_radius,
                y + config.vertical_radius,
                config.error_cap,
            )

            if error < best_error:
                best_error = error
                best = scale, best_x, best_y, size

        if best is None or best_error > config.maximum_error:
            return detection

        scale, left, top, size = best

        anchor = (
            left + size[0] * config.anchor_x,
            top + size[1] * config.anchor_y,
        )

        if not (0 <= anchor[0] < image.shape[1] and 0 <= anchor[1] < image.shape[0]):
            return detection

        return replace(
            detection,
            bbox=(left, top, *size),
            anchor=anchor,
            scale=round(scale, 4),
        )
