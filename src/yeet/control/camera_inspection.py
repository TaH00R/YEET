from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from yeet.control.camera import CameraController
from yeet.control.coordinates import Point
from yeet.vision.camera_registration import (
    CameraRegistrar,
    CameraTransform,
)


@dataclass(frozen=True, slots=True)
class CameraInspectionConfig:
    min_zoom_scale: float = 1.08
    zoom_settle: float = 1.5
    pan_settle: float = 0.8
    restoration_scale_tolerance: float = 0.015
    restoration_translation_tolerance: float = 5.0


@dataclass(frozen=True, slots=True)
class CameraObservation:
    frame: np.ndarray
    transform: CameraTransform
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class CameraInspectionResult:
    overview: np.ndarray
    observations: tuple[CameraObservation, ...]
    restored_frame: np.ndarray
    restoration_transform: CameraTransform | None
    restored: bool
    elapsed_ms: float

    @property
    def zoom_confirmed(self) -> bool:
        return bool(self.observations)

    @property
    def successful(self) -> bool:
        return self.zoom_confirmed and self.restored


class CameraInspector:
    def __init__(
        self,
        camera: CameraController,
        capture: Callable[[], np.ndarray],
        registrar: CameraRegistrar | None = None,
        config: CameraInspectionConfig | None = None,
    ) -> None:
        self.camera = camera
        self.capture = capture
        self.registrar = registrar or CameraRegistrar()
        self.config = config or CameraInspectionConfig()

    def _observe(
        self,
        overview: np.ndarray,
    ) -> CameraObservation | None:
        start = perf_counter()

        frame = self.capture()

        transform = self.registrar.register(
            overview,
            frame,
        )

        if transform is None:
            return None

        if transform.scale < self.config.min_zoom_scale:
            return None

        return CameraObservation(
            frame=frame,
            transform=transform,
            elapsed_ms=(perf_counter() - start) * 1000,
        )

    @staticmethod
    def _matches_overview(
        overview: np.ndarray,
        current: np.ndarray,
    ) -> bool:
        if overview.shape != current.shape:
            return False

        first = cv2.cvtColor(overview, cv2.COLOR_BGR2GRAY)
        second = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)

        difference = cv2.absdiff(first, second)

        mean = float(difference.mean())
        changed = np.count_nonzero(difference > 15) / difference.size

        print(f"Restoration difference: {mean:.4f}, changed: {changed:.4%}")

        return mean <= 1.0 and changed <= 0.01

    def _restore(
        self,
        overview: np.ndarray,
        button: Point,
    ) -> tuple[np.ndarray, CameraTransform | None, bool]:
        current = self.capture()

        transform = self.registrar.register(
            overview,
            current,
        )

        if (
            transform is not None
            and transform.is_identity(
                self.config.restoration_scale_tolerance,
                self.config.restoration_translation_tolerance,
            )
            and self._matches_overview(overview, current)
        ):
            return current, transform, True

        self.camera.zoom_out(steps=5, settle=1.5)

        restored = self.capture()

        transform = self.registrar.register(
            overview,
            restored,
        )

        success = transform is not None and transform.is_identity(
            self.config.restoration_scale_tolerance,
            self.config.restoration_translation_tolerance,
        )

        success = success and self._matches_overview(
            overview,
            restored,
        )

        return restored, transform, success

    def inspect(
        self,
        button: Point,
        pans: tuple[tuple[Point, Point], ...] = (),
    ) -> CameraInspectionResult:
        start = perf_counter()

        overview = self.capture()
        observations = []
        completed_pans = []

        try:
            self.camera.toggle_native_zoom(
                button,
                settle=self.config.zoom_settle,
            )

            observation = self._observe(
                overview,
            )

            if observation is not None:
                observations.append(observation)

            for first, second in pans:
                self.camera.pan(
                    first,
                    second,
                    settle=self.config.pan_settle,
                )

                completed_pans.append((first, second))

                observation = self._observe(
                    overview,
                )

                if observation is not None:
                    observations.append(observation)

        finally:
            try:
                for first, second in reversed(completed_pans):
                    self.camera.pan(
                        second,
                        first,
                        settle=self.config.pan_settle,
                    )
            finally:
                restored, transform, success = self._restore(
                    overview,
                    button,
                )

        return CameraInspectionResult(
            overview=overview,
            observations=tuple(observations),
            restored_frame=restored,
            restoration_transform=transform,
            restored=success,
            elapsed_ms=(perf_counter() - start) * 1000,
        )
