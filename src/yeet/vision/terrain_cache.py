from dataclasses import dataclass
from hashlib import blake2b
from threading import RLock

import numpy as np


@dataclass(frozen=True, slots=True)
class TerrainCacheStats:
    hits: int
    misses: int
    invalidations: int

    @property
    def accesses(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        if self.accesses == 0:
            return 0.0

        return self.hits / self.accesses


def array_signature(
    array: np.ndarray | None,
):
    if array is None:
        return None

    contiguous = np.ascontiguousarray(array)

    digest = blake2b(
        memoryview(contiguous).cast("B"),
        digest_size=16,
    ).digest()

    return (
        contiguous.shape,
        contiguous.dtype.str,
        digest,
    )


class CachedTerrainSegmenter:
    def __init__(
        self,
        segmenter,
    ):
        self.segmenter = segmenter

        self._signature = None
        self._result = None

        self._hits = 0
        self._misses = 0
        self._invalidations = 0

        self._lock = RLock()

    def reconstruct(
        self,
        image: np.ndarray,
        exclusion_mask: np.ndarray | None = None,
    ):
        signature = (
            array_signature(image),
            array_signature(exclusion_mask),
        )

        with self._lock:
            if self._signature == signature and self._result is not None:
                self._hits += 1

                return self._result

            self._misses += 1

            result = self.segmenter.reconstruct(
                image,
                exclusion_mask=exclusion_mask,
            )

            if result.diagnostics.reliable:
                self._signature = signature
                self._result = result
            else:
                self._signature = None
                self._result = None

            return result

    def invalidate(self):
        with self._lock:
            self._signature = None
            self._result = None
            self._invalidations += 1

    def cache_info(self) -> TerrainCacheStats:
        with self._lock:
            return TerrainCacheStats(
                hits=self._hits,
                misses=self._misses,
                invalidations=self._invalidations,
            )
