from dataclasses import dataclass
from math import hypot, isfinite

import cv2
import numpy as np

from yeet.control.coordinates import Point


@dataclass(frozen=True, slots=True)
class CameraTransform:
    scale: float
    translation_x: float
    translation_y: float
    inliers: int
    inlier_ratio: float
    median_error: float

    def __post_init__(self) -> None:
        values = (
            self.scale,
            self.translation_x,
            self.translation_y,
            self.inlier_ratio,
            self.median_error,
        )

        if not all(isfinite(value) for value in values):
            raise ValueError("Transform values must be finite")

        if self.scale <= 0:
            raise ValueError("Scale must be positive")

        if self.inliers < 0:
            raise ValueError("Invalid inlier count")

        if not 0 <= self.inlier_ratio <= 1:
            raise ValueError("Invalid inlier ratio")

        if self.median_error < 0:
            raise ValueError("Invalid registration error")

    def forward(self, point: Point) -> Point:
        return Point(
            point.x * self.scale + self.translation_x,
            point.y * self.scale + self.translation_y,
        )

    def inverse(self, point: Point) -> Point:
        return Point(
            (point.x - self.translation_x) / self.scale,
            (point.y - self.translation_y) / self.scale,
        )

    def inverse_bbox(
        self,
        bbox: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        x, y, width, height = bbox

        if width <= 0 or height <= 0:
            raise ValueError("Invalid bounding box")

        first = self.inverse(Point(x, y))

        second = self.inverse(
            Point(x + width, y + height),
        )

        return (
            round(first.x),
            round(first.y),
            max(1, round(second.x - first.x)),
            max(1, round(second.y - first.y)),
        )

    def is_identity(
        self,
        scale_tolerance: float = 0.015,
        translation_tolerance: float = 5.0,
    ) -> bool:
        return (
            abs(self.scale - 1.0) <= scale_tolerance
            and hypot(
                self.translation_x,
                self.translation_y,
            )
            <= translation_tolerance
        )


@dataclass(frozen=True, slots=True)
class CameraRegistrationConfig:
    max_features: int = 2500
    ratio_threshold: float = 0.75
    min_inliers: int = 12
    min_inlier_ratio: float = 0.35
    max_median_error: float = 3.0
    min_scale: float = 0.25
    max_scale: float = 4.0
    max_rotation_degrees: float = 1.0
    top_exclusion: float = 0.12
    bottom_exclusion: float = 0.08
    foreground_mask_enabled: bool = True
    foreground_min_saturation: int = 65
    foreground_min_value: int = 35
    foreground_dilation: int = 15
    stationary_tolerance: float = 3.0
    scene_change_threshold: float = 1.0
    min_feature_span: float = 24.0


class CameraRegistrar:
    def __init__(
        self,
        config: CameraRegistrationConfig | None = None,
    ) -> None:
        self.config = config or CameraRegistrationConfig()

        self.detector = cv2.SIFT_create(
            nfeatures=self.config.max_features,
        )

        self.matcher = cv2.BFMatcher(
            cv2.NORM_L2,
        )

    def _features(self, image: np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected uint8 BGR image")

        height, width = image.shape[:2]

        mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        y0 = round(
            height * self.config.top_exclusion,
        )

        y1 = round(
            height * (1 - self.config.bottom_exclusion),
        )

        mask[y0:y1] = 255

        if self.config.foreground_mask_enabled:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            hue, saturation, value = cv2.split(hsv)

            foreground = (
                (saturation > self.config.foreground_min_saturation)
                & ((hue < 100) | (hue > 165))
                & (value > self.config.foreground_min_value)
            ).astype(np.uint8) * 255

            kernel = np.ones(
                (
                    self.config.foreground_dilation,
                    self.config.foreground_dilation,
                ),
                dtype=np.uint8,
            )

            foreground = cv2.dilate(foreground, kernel)
            mask = cv2.bitwise_and(mask, foreground)

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        return self.detector.detectAndCompute(
            gray,
            mask,
        )

    def register(
        self,
        reference: np.ndarray,
        observation: np.ndarray,
    ) -> CameraTransform | None:
        if reference.shape != observation.shape:
            raise ValueError("Frame dimensions changed")

        first_points, first_descriptors = self._features(
            reference,
        )

        second_points, second_descriptors = self._features(
            observation,
        )

        if (
            first_descriptors is None
            or second_descriptors is None
            or len(second_descriptors) < 2
        ):
            return None

        if len(first_descriptors) < 2:
            return None

        forward = self.matcher.knnMatch(
            first_descriptors,
            second_descriptors,
            k=2,
        )

        backward = self.matcher.knnMatch(
            second_descriptors,
            first_descriptors,
            k=2,
        )

        reverse_matches = {
            pair[0].queryIdx: pair[0].trainIdx
            for pair in backward
            if len(pair) == 2
            and pair[0].distance < self.config.ratio_threshold * pair[1].distance
        }

        matches = [
            pair[0]
            for pair in forward
            if len(pair) == 2
            and pair[0].distance < self.config.ratio_threshold * pair[1].distance
            and reverse_matches.get(pair[0].trainIdx) == pair[0].queryIdx
        ]

        if len(matches) < self.config.min_inliers:
            return None

        source = np.float32(
            [first_points[match.queryIdx].pt for match in matches],
        )

        target = np.float32(
            [second_points[match.trainIdx].pt for match in matches],
        )

        difference = cv2.absdiff(reference, observation)
        scene_change = float(difference.mean())

        if scene_change > self.config.scene_change_threshold:
            displacement = np.linalg.norm(target - source, axis=1)
            moving = displacement > self.config.stationary_tolerance

            source = source[moving]
            target = target[moving]

        if len(source) < self.config.min_inliers:
            return None

        matrix, inliers = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=3000,
            confidence=0.99,
        )

        if matrix is None or inliers is None:
            return None

        accepted = inliers.ravel().astype(bool)

        count = int(np.count_nonzero(accepted))
        ratio = count / len(matches)

        if count < self.config.min_inliers or ratio < self.config.min_inlier_ratio:
            return None

        rotation = float(
            np.degrees(
                np.arctan2(
                    matrix[1, 0],
                    matrix[0, 0],
                ),
            ),
        )

        if abs(rotation) > self.config.max_rotation_degrees:
            return None

        source = source[accepted].astype(np.float64)
        target = target[accepted].astype(np.float64)

        source_span = float(np.linalg.norm(np.ptp(source, axis=0)))
        target_span = float(np.linalg.norm(np.ptp(target, axis=0)))

        if min(source_span, target_span) < self.config.min_feature_span:
            return None

        source_mean = source.mean(axis=0)
        target_mean = target.mean(axis=0)

        centered_source = source - source_mean
        centered_target = target - target_mean

        denominator = float(
            np.sum(centered_source**2),
        )

        if denominator <= 0:
            return None

        scale = float(
            np.sum(centered_source * centered_target) / denominator,
        )

        if not self.config.min_scale <= scale <= self.config.max_scale:
            return None

        translation = target_mean - scale * source_mean

        predicted = source * scale + translation

        errors = np.linalg.norm(
            predicted - target,
            axis=1,
        )

        median_error = float(np.median(errors))

        if median_error > self.config.max_median_error:
            return None

        return CameraTransform(
            scale=scale,
            translation_x=float(translation[0]),
            translation_y=float(translation[1]),
            inliers=count,
            inlier_ratio=ratio,
            median_error=median_error,
        )
