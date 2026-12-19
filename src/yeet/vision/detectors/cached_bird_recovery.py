from dataclasses import dataclass
from hashlib import blake2b

import numpy as np

from yeet.vision.detectors.contextual_birds import (
    BirdSearchConfig,
    build_search_region,
)


@dataclass(frozen=True, slots=True)
class BirdRecoveryCacheStats:
    hits: int
    misses: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses

        return self.hits / total if total else 0.0


class CachedBirdRecovery:
    def __init__(
        self,
        recovery,
    ):
        self.recovery = recovery

        config = recovery.config

        self.search_config = BirdSearchConfig(
            backward_extent=max(
                config.backward_extent,
                config.forward_extent,
            ),
            forward_extent=max(
                config.backward_extent,
                config.forward_extent,
            ),
            upward_extent=config.upward_extent,
            downward_extent=config.downward_extent,
            min_slingshot_score=0.0,
        )

        self._key = None
        self._result = None

        self._hits = 0
        self._misses = 0

    def _signature(
        self,
        hsv,
        slingshot,
        existing,
    ):
        height, width = hsv.shape[:2]

        region, used_fallback = build_search_region(
            width,
            height,
            slingshot,
            self.search_config,
        )

        patch = np.ascontiguousarray(region.crop(hsv))

        digest = blake2b(
            memoryview(patch).cast("B"),
            digest_size=16,
        ).digest()

        return (
            hsv.shape,
            hsv.dtype.str,
            region.bbox,
            used_fallback,
            slingshot,
            existing,
            digest,
        )

    def recover(
        self,
        hsv,
        slingshot,
        existing,
    ):
        if slingshot is None:
            self.invalidate()

            return self.recovery.recover(
                hsv,
                slingshot,
                existing,
            )

        key = self._signature(
            hsv,
            slingshot,
            existing,
        )

        if key == self._key and self._result is not None:
            self._hits += 1

            return self._result

        self._misses += 1

        result = self.recovery.recover(
            hsv,
            slingshot,
            existing,
        )

        self._key = key
        self._result = result

        return result

    def invalidate(self):
        self._key = None
        self._result = None

    def cache_info(
        self,
    ) -> BirdRecoveryCacheStats:
        return BirdRecoveryCacheStats(
            hits=self._hits,
            misses=self._misses,
        )
