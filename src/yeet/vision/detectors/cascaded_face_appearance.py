from dataclasses import dataclass

from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceClassifier,
    ShortlistConfig,
)


@dataclass(frozen=True, slots=True)
class CascadeStats:
    fast_matches: int
    exhaustive_fallbacks: int

    @property
    def fallback_rate(self):
        total = self.fast_matches + self.exhaustive_fallbacks

        return self.exhaustive_fallbacks / total if total else 0.0


class CascadedFaceAppearanceClassifier:
    def __init__(
        self,
        registry,
        min_score=0.74,
        min_margin=0.025,
    ):
        self.min_score = min_score
        self.min_margin = min_margin

        self.optimized = OptimizedAppearanceClassifier(
            registry,
            shortlist_config=ShortlistConfig(
                species_limit=4,
                templates_per_species=4,
            ),
        )

        self.reference = self.optimized.reference
        self.templates = self.reference.templates

        self._fast_matches = 0
        self._exhaustive_fallbacks = 0

    def classify(self, image, bbox, species=None):
        result = self.optimized.classify(
            image,
            bbox,
            species=species,
        ).appearance

        best = result.best

        if (
            best is not None
            and best.species == "pig"
            and best.score >= self.min_score
            and result.margin >= self.min_margin
        ):
            self._fast_matches += 1
            return result

        self._exhaustive_fallbacks += 1

        return self.reference.classify(
            image,
            bbox,
            species=species,
        )

    def stats(self):
        return CascadeStats(
            fast_matches=self._fast_matches,
            exhaustive_fallbacks=self._exhaustive_fallbacks,
        )
