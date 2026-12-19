from collections.abc import Callable, Mapping
from typing import Protocol

import numpy as np

from yeet.vision.adapters import (
    adapt_bird,
    adapt_pig,
    adapt_slingshot,
    resolve_species,
)
from yeet.vision.block_pipeline import BlockPipeline
from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.detectors.birds import BirdDetector
from yeet.vision.detectors.entity_verification import VerifiedEntity
from yeet.vision.detectors.pigs import PigDetector
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
    find_loaded_bird,
)
from yeet.vision.entity_perception import EntityPerceptionEngine
from yeet.world.abilities import BirdAbility, BirdSpecies
from yeet.world.entities import BirdStatus
from yeet.world.geometry import FrameSize
from yeet.world.state import (
    ObservationCoverage,
    PerceptionCoverage,
    WorldPhase,
    WorldState,
)


class SlingshotLocator(Protocol):
    def detect(
        self,
        image: np.ndarray,
    ) -> SlingshotDetection | None: ...


class PerceptionEngine:
    def __init__(
        self,
        slingshot_detector: SlingshotLocator,
        bird_detector: BirdDetector | None = None,
        pig_detector: PigDetector | None = None,
        block_pipeline: BlockPipeline | None = None,
        entity_engine: EntityPerceptionEngine | None = None,
    ) -> None:
        self.slingshot_detector = slingshot_detector

        self.bird_detector = (
            bird_detector if bird_detector is not None else BirdDetector()
        )

        self.pig_detector = pig_detector if pig_detector is not None else PigDetector()

        self.block_pipeline = block_pipeline
        self.entity_engine = entity_engine

        self.last_entity_result = None
        self.pig_inspection: (
            Callable[
                [np.ndarray, tuple[VerifiedEntity, ...]],
                tuple[VerifiedEntity, ...],
            ]
            | None
        ) = None

    def analyze(
        self,
        image: np.ndarray,
        *,
        frame_id: int,
        timestamp: float,
        phase: WorldPhase = WorldPhase.UNKNOWN,
        score: int | None = None,
        high_score: int | None = None,
        known_slingshot: SlingshotDetection | None = None,
        standard_rules: bool = False,
        ability_overrides: Mapping[
            BirdSpecies,
            BirdAbility,
        ]
        | None = None,
    ) -> WorldState:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or image.size == 0
        ):
            raise ValueError("Expected a nonempty uint8 BGR image")

        self.last_entity_result = None

        height, width = image.shape[:2]

        frame_size = FrameSize(
            width=int(width),
            height=int(height),
        )

        if phase not in (
            WorldPhase.PLAYING,
            WorldPhase.UNKNOWN,
        ):
            return WorldState(
                frame_id=frame_id,
                timestamp=timestamp,
                frame_size=frame_size,
                phase=phase,
                score=score,
                high_score=high_score,
            )

        hsv = bgr_to_hsv_opencv(image)

        slingshot_detection = known_slingshot
        reused = known_slingshot is not None

        if slingshot_detection is None:
            slingshot_detection = self.slingshot_detector.detect(image)

        slingshot = None

        if slingshot_detection is not None:
            slingshot = adapt_slingshot(
                slingshot_detection,
                reused=reused,
            )

            if not frame_size.contains(slingshot.anchor):
                raise ValueError("Slingshot anchor outside frame")

            if slingshot.bbox.clip(frame_size) != slingshot.bbox:
                raise ValueError("Slingshot bounding box outside frame")

        loaded_detection = None

        if self.entity_engine is not None and slingshot_detection is not None:
            result = self.entity_engine.analyze(
                image,
                slingshot_detection,
            )

            self.last_entity_result = result

            bird_detections = result.birds
            pig_detections = result.pigs

            if self.pig_inspection is not None:
                pig_detections = self.pig_inspection(
                    image,
                    tuple(pig_detections),
                )
            loaded_detection = result.loaded_bird

        else:
            bird_result = self.bird_detector.detect_hsv(hsv)

            pig_result = self.pig_detector.detect_hsv(hsv)

            bird_detections = bird_result.detections
            pig_detections = pig_result.detections

            if slingshot_detection is not None:
                loaded_detection = find_loaded_bird(
                    slingshot_detection,
                    bird_detections,
                )

        overrides = ability_overrides if ability_overrides is not None else {}

        birds = []

        for entity_id, detection in enumerate(
            bird_detections,
            start=1,
        ):
            species = resolve_species(detection.kind)

            status = (
                BirdStatus.LOADED
                if detection is loaded_detection
                else BirdStatus.UNKNOWN
            )

            birds.append(
                adapt_bird(
                    detection,
                    entity_id,
                    status=status,
                    ability_override=overrides.get(species),
                    standard_rules=standard_rules,
                )
            )

        pigs = tuple(
            adapt_pig(
                detection,
                entity_id,
            )
            for entity_id, detection in enumerate(
                pig_detections,
                start=len(birds) + 1,
            )
        )

        blocks = ()
        block_coverage = ObservationCoverage.UNOBSERVED

        if self.block_pipeline is not None:
            exclusions = [bird.bbox for bird in birds]

            exclusions.extend(pig.bbox for pig in pigs)

            if slingshot is not None:
                exclusions.append(slingshot.bbox)

            result = self.block_pipeline.detect(
                image,
                hsv=hsv,
                exclusions=tuple(exclusions),
                start_id=(len(birds) + len(pigs) + 1),
            )

            blocks = result.blocks

            block_coverage = ObservationCoverage.PARTIAL

        return WorldState(
            frame_id=frame_id,
            timestamp=timestamp,
            frame_size=frame_size,
            phase=phase,
            birds=tuple(birds),
            pigs=pigs,
            blocks=blocks,
            slingshot=slingshot,
            score=score,
            high_score=high_score,
            coverage=PerceptionCoverage(
                birds=ObservationCoverage.PARTIAL,
                pigs=ObservationCoverage.PARTIAL,
                blocks=block_coverage,
            ),
        )
