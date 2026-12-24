from dataclasses import dataclass

import cv2
import numpy as np

from yeet.vision.detectors.entity_verification import bbox_iou


@dataclass(frozen=True, slots=True)
class PigFaceRecoveryConfig:
    min_area: int = 24
    min_extent: int = 6
    max_extent: int = 128
    min_aspect: float = 0.45
    max_aspect: float = 3.0
    min_fill: float = 0.20
    min_score: float = 0.74
    min_margin: float = 0.025
    max_candidates: int = 48


@dataclass(frozen=True, slots=True)
class PigFaceDetection:
    bbox: tuple[int, int, int, int]
    candidate_bbox: tuple[int, int, int, int]
    score: float
    margin: float
    sprite_name: str


def overlaps(first, second):
    if bbox_iou(first, second) >= 0.25:
        return True

    ax, ay, aw, ah = first
    bx, by, bw, bh = second

    intersection = (
        max(0, min(ax + aw, bx + bw) - max(ax, bx))
        * max(0, min(ay + ah, by + bh) - max(ay, by))
    )

    smaller = min(aw * ah, bw * bh)

    return smaller > 0 and intersection / smaller >= 0.60


class PigFaceRecovery:
    def __init__(self, classifier, config=None):
        self.classifier = classifier
        self.config = config or PigFaceRecoveryConfig()
        self.kernel = np.ones((3, 3), dtype=np.uint8)

    def candidates(self, image):
        config = self.config

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(
            hsv,
            np.array([30, 65, 65]),
            np.array([90, 255, 255]),
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.kernel,
        )

        count, _, stats, _ = cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )

        candidates = []

        for index in range(1, count):
            x, y, w, h, area = (
                int(value) for value in stats[index]
            )

            if area < config.min_area:
                continue

            if min(w, h) < config.min_extent:
                continue

            if max(w, h) > config.max_extent:
                continue

            aspect = w / h
            fill = area / (w * h)

            if not config.min_aspect <= aspect <= config.max_aspect:
                continue

            if fill < config.min_fill:
                continue

            candidates.append(((x, y, w, h), area))

        candidates.sort(
            key=lambda item: (-item[1], item[0])
        )

        return tuple(
            bbox
            for bbox, _ in candidates[:config.max_candidates]
        )

    def recover(self, image, existing=()):
        config = self.config

        accepted = []
        candidates = self.candidates(image)

        existing = tuple(existing)

        for bbox in candidates:
            if any(
                overlaps(bbox, previous)
                for previous in existing
            ):
                continue

            result = self.classifier.classify(
                image,
                bbox,
            )

            best = result.best

            if best is None:
                continue

            if best.species != "pig":
                continue

            if best.score < config.min_score:
                continue

            if result.margin < config.min_margin:
                continue

            if any(
                overlaps(best.bbox, previous)
                for previous in existing
            ):
                continue

            accepted.append(
                PigFaceDetection(
                    bbox=best.bbox,
                    candidate_bbox=bbox,
                    score=best.score,
                    margin=result.margin,
                    sprite_name=best.sprite_name,
                )
            )

        retained = []

        for detection in sorted(
            accepted,
            key=lambda item: (-item.score, -item.margin),
        ):
            if any(
                overlaps(detection.bbox, previous.bbox)
                for previous in retained
            ):
                continue

            retained.append(detection)

        return tuple(retained)