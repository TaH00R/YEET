from statistics import median, quantiles
from time import perf_counter_ns

from yeet.control.post_shot_consensus import (
    InventoryObservation,
    resolve_inventory,
)
from yeet.control.spatial_inventory import (
    InventoryFrame,
    resolve_spatial_inventory,
)
from yeet.world.geometry import BoundingBox


def main():
    left = BoundingBox(372, 841, 21, 21)
    right = BoundingBox(399, 840, 24, 24)
    loaded = BoundingBox(472, 763, 22, 21)

    frames = tuple(
        InventoryFrame(queue, loaded, "red", 8)
        for queue in (
            (left,),
            (left, right),
            (left,),
            (right,),
        )
    )

    raw = tuple(
        InventoryObservation(
            frame.birds,
            frame.blocks,
            frame.loaded_species,
        )
        for frame in frames
    )

    previous = resolve_inventory(raw)
    current = resolve_spatial_inventory(frames)

    print("========== INVENTORY REGRESSION ==========")
    print(f"Raw counts: {[frame.birds for frame in frames]}")
    print("Expected: 3")
    print(f"Previous: {previous.observation.birds}")
    print(f"Spatial: {current.observation.birds}")
    print(f"Queue support: {current.queue_support}")
    print(f"Regression passed: {current.observation.birds == 3}")

    timings = []

    for _ in range(10000):
        start = perf_counter_ns()
        result = resolve_spatial_inventory(frames)
        timings.append(
            (perf_counter_ns() - start) / 1000,
        )

        if result != current:
            raise RuntimeError("Non-deterministic consensus")

    percentiles = quantiles(timings, n=100)

    print("\n========== PERFORMANCE ==========")
    print(f"Iterations: {len(timings):,}")
    print(f"Median: {median(timings):.4f} us")
    print(f"P95: {percentiles[94]:.4f} us")
    print(f"P99: {percentiles[98]:.4f} us")
    print(f"Throughput: {1e6 / median(timings):,.0f} resolutions/s")
    print("Deterministic: True")


if __name__ == "__main__":
    main()
