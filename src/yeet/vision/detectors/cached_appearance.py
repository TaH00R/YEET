from collections import OrderedDict
from dataclasses import dataclass
from hashlib import blake2b
from math import ceil

import numpy as np


@dataclass(frozen=True, slots=True)
class RecognitionCacheStats:
    hits: int
    misses: int
    entries: int
    evictions: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses

        return self.hits / total if total else 0.0


class CachedAppearanceClassifier:
    def __init__(
        self,
        classifier,
        max_entries: int = 2048,
        padding: float = 0.75,
    ):
        if max_entries <= 0:
            raise ValueError("Invalid cache capacity")

        if padding < 0:
            raise ValueError("Invalid cache padding")

        self.classifier = classifier
        self.max_entries = max_entries
        self.padding = padding

        self.templates = classifier.templates

        self._cache = OrderedDict()

        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def _signature(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        species: tuple[str, ...] | None,
    ):
        height, width = image.shape[:2]

        x, y, w, h = bbox

        padding = ceil(max(w, h) * self.padding)

        x0 = max(0, x - padding)
        y0 = max(0, y - padding)

        x1 = min(width, x + w + padding)
        y1 = min(height, y + h + padding)

        patch = np.ascontiguousarray(image[y0:y1, x0:x1])

        digest = blake2b(
            memoryview(patch).cast("B"),
            digest_size=16,
        ).digest()

        return (
            image.shape,
            image.dtype.str,
            bbox,
            (x0, y0, x1, y1),
            species,
            digest,
        )

    def classify(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        species: tuple[str, ...] | None = None,
    ):
        signature = self._signature(
            image,
            bbox,
            species,
        )

        if signature in self._cache:
            self._hits += 1

            result = self._cache.pop(signature)

            self._cache[signature] = result

            return result

        self._misses += 1

        result = self.classifier.classify(
            image,
            bbox,
            species=species,
        )

        self._cache[signature] = result

        if len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)

            self._evictions += 1

        return result

    def recognition_cache_info(self):
        return RecognitionCacheStats(
            hits=self._hits,
            misses=self._misses,
            entries=len(self._cache),
            evictions=self._evictions,
        )

    def cache_info(self):
        return self.classifier.cache_info()

    def clear_cache(self):
        self._cache.clear()

        self._hits = 0
        self._misses = 0
        self._evictions = 0

        self.classifier.clear_cache()
