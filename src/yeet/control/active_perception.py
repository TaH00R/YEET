from dataclasses import dataclass

import numpy as np

from yeet.control.camera_inspection import CameraInspector
from yeet.control.coordinates import Point
from yeet.vision.detectors.entity_verification import VerifiedEntity
from yeet.vision.inspection_perception import InspectionPigPerception
from yeet.vision.inspection_policy import InspectionPolicy
from yeet.vision.multiview_pigs import MultiViewPigFusion


@dataclass(slots=True)
class ActivePerceptionStats:
    inspections: int = 0
    skipped: int = 0
    recovered: int = 0
    duplicates: int = 0
    rejected: int = 0
    views: int = 0
    elapsed_ms: float = 0.0


class ActivePerception:
    def __init__(
        self,
        inspector: CameraInspector,
        perception: InspectionPigPerception,
        policy: InspectionPolicy | None = None,
        fusion: MultiViewPigFusion | None = None,
    ) -> None:
        self.inspector = inspector
        self.perception = perception
        self.policy = policy or InspectionPolicy()
        self.fusion = fusion or MultiViewPigFusion()
        self.stats = ActivePerceptionStats()
        self.restored_frame: np.ndarray | None = None
        self.enabled = False

    def begin_turn(self) -> None:
        self.stats = ActivePerceptionStats()
        self.restored_frame = None
        self.enabled = True

    def end_turn(self) -> None:
        self.enabled = False

    def inspect(
        self,
        image: np.ndarray,
        pigs: tuple[VerifiedEntity, ...],
    ) -> tuple[VerifiedEntity, ...]:
        if not self.enabled:
            return pigs

        decision = self.policy.evaluate(
            pigs,
            playing=True,
            settled=True,
            inspections_used=self.stats.inspections,
        )

        if not decision.required:
            self.stats.skipped += 1
            return pigs

        button = self.inspector.camera.mouse.mapper.desktop_to_image(
            Point(75, 783),
        )

        print("\n========== ACTIVE PERCEPTION ==========")
        print(f"Reason: {decision.reason.value}")
        print(f"Overview pigs: {len(pigs)}")

        self.stats.inspections += 1

        height, width = image.shape[:2]

        pans = (
            (
                Point(width * 0.80, height * 0.45),
                Point(width * 0.25, height * 0.45),
            ),
        )

        inspection = self.inspector.inspect(
            button,
            pans=pans,
        )

        self.stats.elapsed_ms += inspection.elapsed_ms

        if not inspection.restored:
            self.end_turn()
            raise RuntimeError("Active perception failed to restore camera")

        reference = self.inspector.registrar.register(
            image,
            inspection.overview,
        )

        if reference is None or not reference.is_identity():
            self.end_turn()
            raise RuntimeError("Overview changed before active inspection")

        self.restored_frame = inspection.restored_frame

        result = self.fusion.fuse(
            pigs, inspection, self.perception.detect, detect_view=self.perception.detect
        )

        self.stats.recovered += result.recovered_count
        self.stats.duplicates += result.duplicate_count
        self.stats.rejected += result.rejected_count
        self.stats.views += result.views_processed

        print(f"Views processed: {result.views_processed}")
        print(f"Recovered pigs: {result.recovered_count}")
        print(f"Duplicates: {result.duplicate_count}")
        print(f"Rejected: {result.rejected_count}")
        print(f"Total pigs: {result.count}")
        print(f"Camera restored: {result.restored}")
        print(f"Inspection: {inspection.elapsed_ms:.3f} ms")

        return result.pigs
