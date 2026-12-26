from pathlib import Path

import cv2

from yeet.vision.adaptive_terrain import (
    AdaptiveTerrainSegmenter,
)
from yeet.vision.block_pipeline import BlockPipeline
from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotDetector,
)
from yeet.vision.detectors.bidirectional_birds import (
    BidirectionalBirdRecovery,
)
from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
    universal_profiles,
)
from yeet.vision.detectors.cached_appearance import (
    CachedAppearanceClassifier,
)
from yeet.vision.detectors.cached_bird_recovery import (
    CachedBirdRecovery,
)
from yeet.vision.detectors.candidate_pigs import (
    CandidatePigConfig,
    CandidatePigDetector,
)
from yeet.vision.detectors.contextual_birds import (
    BirdSearchConfig,
    ContextualBirdDetector,
)
from yeet.vision.detectors.contextual_verification import (
    ContextualVerificationPolicy,
)
from yeet.vision.detectors.entity_verification import (
    EntityVerifier,
)
from yeet.vision.detectors.hybrid_pigs import (
    HybridPigDetector,
)
from yeet.vision.detectors.occluded_appearance import (
    OccludedAppearanceClassifier,
)
from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceClassifier,
    ShortlistConfig,
)
from yeet.vision.detectors.pigs import PigDetector
from yeet.vision.detectors.refined_slingshot import (
    RefinedSlingshotDetector,
)
from yeet.vision.detectors.sprite_pigs import (
    SpritePigConfig,
    SpritePigDetector,
)
from yeet.vision.entity_perception import (
    EntityPerceptionEngine,
)
from yeet.vision.perception import PerceptionEngine
from yeet.vision.scene_terrain_cache import (
    SceneAwareTerrainSegmenter,
)
from yeet.vision.sprite_registry import SpriteRegistry


def create_production_perception(
    templates: Path,
    sprites: Path,
    *,
    refined: bool = True,
    include_blocks: bool = True,
) -> PerceptionEngine:
    template = cv2.imread(str(templates / "slingshot.png"))

    if template is None:
        raise FileNotFoundError("Slingshot template unavailable")

    locator = AdaptiveSlingshotDetector(template)

    pipeline = None

    if include_blocks:
        pipeline = BlockPipeline()
        pipeline.warmup()

    pig_directory = templates / "pigs"

    legacy_pigs = (
        HybridPigDetector(pig_directory) if pig_directory.is_dir() else PigDetector()
    )

    if not refined:
        return PerceptionEngine(
            slingshot_detector=locator,
            pig_detector=legacy_pigs,
            block_pipeline=pipeline,
        )

    registry = SpriteRegistry(sprites)

    if registry.missing_species:
        raise ValueError(f"Missing sprite species: {registry.missing_species}")

    classifier = CachedAppearanceClassifier(
        OptimizedAppearanceClassifier(
            registry,
            shortlist_config=ShortlistConfig(
                species_limit=2,
                templates_per_species=2,
            ),
        )
    )

    universal = BirdDetector(
        BirdDetectorConfig(
            profiles=universal_profiles(),
        )
    )

    contextual = ContextualBirdDetector(
        universal,
        BirdSearchConfig(
            min_slingshot_score=0.0,
        ),
    )

    pig_detector = CandidatePigDetector(
        baseline=PigDetector(),
        recovery=legacy_pigs,
        config=CandidatePigConfig(
            recover_empty=True,
            relaxed_enabled=True,
            cache_enabled=True,
            max_relaxed_candidates=48,
            sprite_recovery_enabled=False,
        ),
        sprite_detector=SpritePigDetector(
            registry,
            SpritePigConfig(
                sizes=(16, 20, 24, 28, 32, 36, 44, 56, 72, 96),
                min_score=0.82,
            ),
        ),
    )
    verifier = EntityVerifier(
        classifier,
        policy=ContextualVerificationPolicy(),
        loaded_classifier=CachedAppearanceClassifier(
            classifier.classifier.reference,
            max_entries=128,
        ),
        occluded_classifier=CachedAppearanceClassifier(
            OccludedAppearanceClassifier(
                classifier.classifier.reference,
            ),
            max_entries=128,
        ),
        scene_scale_classifier=classifier.classifier.reference,
    )

    recovery = CachedBirdRecovery(BidirectionalBirdRecovery())

    terrain = SceneAwareTerrainSegmenter(AdaptiveTerrainSegmenter())

    entity_engine = EntityPerceptionEngine(
        bird_detector=contextual,
        pig_detector=pig_detector,
        verifier=verifier,
        recovery=recovery,
        terrain_segmenter=terrain,
    )

    return PerceptionEngine(
        slingshot_detector=RefinedSlingshotDetector(template, locator),
        bird_detector=universal,
        pig_detector=legacy_pigs,
        block_pipeline=pipeline,
        entity_engine=entity_engine,
    )
