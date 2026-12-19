import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from yeet.vision.sprite_registry import (
    SPECIES,
    SpriteRegistry,
    SpriteState,
)


def report_latency(
    name: str,
    samples: list[float],
    unit: str,
) -> None:
    values = np.asarray(samples)

    print(f"\n{name}")
    print(f"  Mean:   {values.mean():.4f} {unit}")
    print(f"  Median: {np.median(values):.4f} {unit}")
    print(f"  P95:    {np.percentile(values, 95):.4f} {unit}")
    print(f"  P99:    {np.percentile(values, 99):.4f} {unit}")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/assets/game_sprites"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("--iterations must be positive")

    registry = SpriteRegistry(args.directory)

    print("========== SPRITE REGISTRY ==========")
    print(f"Registered: {registry.count}")
    print(f"Ignored: {len(registry.ignored)}")
    print(f"Array memory: {registry.memory_bytes / 1024:.2f} KiB")

    print("\n========== SPECIES COVERAGE ==========")

    for species in SPECIES:
        sprites = registry.get(species)
        states = Counter(sprite.state.value for sprite in sprites)

        print(f"\n{species.upper()}: {len(sprites)}")

        for state, count in sorted(states.items()):
            print(f"  {state}: {count}")

        for sprite in sprites:
            print(
                f"  {sprite.name}: "
                f"{sprite.width}x{sprite.height} "
                f"[{sprite.state.value}]"
            )

    print("\n========== MISSING SPECIES ==========")
    print(", ".join(registry.missing_species) or "None")

    print("\n========== IGNORED BIRD ASSETS ==========")

    for name in registry.ignored:
        if name.upper().startswith("BIRD_"):
            print(name)

    print("\n========== INITIALIZATION ==========")

    initialization = []

    for _ in range(args.iterations):
        start = perf_counter_ns()
        loaded = SpriteRegistry(args.directory)
        elapsed = perf_counter_ns() - start

        assert loaded.count == registry.count

        initialization.append(elapsed / 1e6)

    report_latency(
        "Registry initialization",
        initialization,
        "ms",
    )

    retrieval = []
    filtered = []

    for index in range(10000):
        species = SPECIES[index % len(SPECIES)]

        start = perf_counter_ns()
        registry.get(species)
        retrieval.append((perf_counter_ns() - start) / 1e3)

        start = perf_counter_ns()

        registry.get(
            species,
            (
                SpriteState.IDLE,
                SpriteState.BLINK,
            ),
        )

        filtered.append((perf_counter_ns() - start) / 1e3)

    print("\n========== CACHED RETRIEVAL ==========")

    report_latency(
        "Species lookup",
        retrieval,
        "us",
    )

    report_latency(
        "State-filtered lookup",
        filtered,
        "us",
    )

    print("\n========== VALIDATION ==========")

    for sprite in registry.sprites:
        assert sprite.image.shape[:2] == sprite.mask.shape
        assert sprite.gray.shape == sprite.mask.shape
        assert sprite.active_pixels >= 16
        assert not sprite.image.flags.writeable
        assert not sprite.mask.flags.writeable

    print("All registry invariants satisfied")


if __name__ == "__main__":
    main()
