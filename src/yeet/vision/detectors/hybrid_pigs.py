from dataclasses import replace
from math import hypot
from pathlib import Path

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.detectors.pig_templates import (
    PigTemplateDetector,
    box_iou,
)
from yeet.vision.detectors.pigs import PigDetector


def same_pig(first, second):
    if box_iou(first.bbox, second.bbox) >= 0.25:
        return True

    ax, ay = first.center
    bx, by = second.center

    diameter = min(
        first.bbox[2],
        first.bbox[3],
        second.bbox[2],
        second.bbox[3],
    )

    return (
        hypot(
            ax - bx,
            ay - by,
        )
        <= diameter * 0.35
    )


def merge_detections(baseline, appearance):
    accepted = list(baseline)

    for candidate in sorted(
        appearance,
        key=lambda item: item.score,
        reverse=True,
    ):
        if any(same_pig(candidate, existing) for existing in accepted):
            continue

        accepted.append(candidate)

    return tuple(
        sorted(
            accepted,
            key=lambda item: item.center,
        )
    )


class HybridPigDetector:
    def __init__(
        self,
        directory: Path,
        baseline=None,
        appearance=None,
    ):
        self.baseline = baseline or PigDetector()

        self.appearance = appearance or PigTemplateDetector(directory)

    def detect(self, image):
        return self.detect_hsv(bgr_to_hsv_opencv(image))

    def detect_hsv(self, hsv):
        baseline = self.baseline.detect_hsv(hsv)

        appearance = self.appearance.detect_hsv(hsv)

        detections = merge_detections(
            baseline.detections,
            appearance,
        )

        return replace(
            baseline,
            detections=detections,
        )
