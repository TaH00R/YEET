from random import Random
from statistics import mean, median
from time import perf_counter_ns

from yeet.world.geometry import BoundingBox
from yeet.world.identity_resolution import (
    IdentityResolutionConfig,
    IdentityResolvedRegistry,
)
from yeet.world.registry import (
    EntityCategory,
    EntityRegistry,
    RegistryObservation,
    TrackKey,
)


def observation(
    track_id,
    x,
    y,
):
    bbox = BoundingBox(
        round(x),
        round(y),
        30,
        30,
    )

    return RegistryObservation(
        key=TrackKey(
            EntityCategory.PIG,
            track_id,
        ),
        position=bbox.center,
        bbox=bbox,
    )


def update(
    registry,
    observations,
    frame,
):
    return registry.update(
        observations=observations,
        active_tracks=[item.key for item in observations],
        frame=frame,
    )


def generate_sequence(
    count,
    spacing,
    jitter,
    gap,
    cycles,
    seed,
    movement=0,
    crossing=False,
):
    rng = Random(seed)

    positions = [
        [
            100.0 + (i % 10) * spacing,
            100.0 + (i // 10) * spacing,
        ]
        for i in range(count)
    ]

    sequence = []

    next_track = 1
    frame = 1

    for cycle in range(cycles + 1):
        if cycle:
            frame += gap

            sequence.append((frame, [], {}))

            frame += 1

            if crossing:
                for i in range(0, count - 1, 2):
                    positions[i], positions[i + 1] = (
                        positions[i + 1],
                        positions[i],
                    )
            else:
                for position in positions:
                    position[0] += rng.randint(
                        -movement,
                        movement,
                    )

                    position[1] += rng.randint(
                        -movement,
                        movement,
                    )

        observations = []
        identities = {}

        for index, position in enumerate(positions):
            noise = jitter if cycle else 0

            obs = observation(
                next_track,
                position[0]
                + rng.randint(
                    -noise,
                    noise,
                ),
                position[1]
                + rng.randint(
                    -noise,
                    noise,
                ),
            )

            observations.append(obs)

            identities[obs.key] = index

            next_track += 1

        rng.shuffle(observations)

        sequence.append(
            (
                frame,
                observations,
                identities,
            )
        )

    return sequence


def evaluate(
    registry,
    sequence,
    count,
):
    identity_map = {}
    original_ids = {}

    correct = 0
    incorrect = 0
    retained = 0
    attempts = 0
    created = 0
    ambiguous = 0

    timings = []
    raw_errors = []
    adjusted_errors = []

    for index, item in enumerate(sequence):
        frame, observations, identities = item

        start = perf_counter_ns()

        result = update(
            registry,
            observations,
            frame,
        )

        elapsed = (perf_counter_ns() - start) / 1e6

        for entity_id in result.created:
            entity = registry.get(entity_id)

            physical_id = identities[entity.current_track]

            identity_map[entity_id] = physical_id

            if index == 0:
                original_ids[physical_id] = entity_id

        if not observations or index == 0:
            continue

        timings.append(elapsed)

        attempts += len(observations)
        created += len(result.created)
        ambiguous += len(result.ambiguous)

        for match in result.reidentified:
            actual = identities[match.new_track]

            if identity_map[match.entity_id] == actual:
                correct += 1
            else:
                incorrect += 1

            if original_ids[actual] == match.entity_id:
                retained += 1

        raw = result.snapshot.count(EntityCategory.PIG).expected_count

        raw_errors.append(abs(raw - count))

        if isinstance(
            registry,
            IdentityResolvedRegistry,
        ):
            estimate = registry.estimate_count(EntityCategory.PIG)

            adjusted_errors.append(abs(estimate.adjusted_expected_count - count))

    raw = registry.snapshot().count(EntityCategory.PIG).expected_count

    adjusted = raw
    aliases = 0
    stale = 0

    if isinstance(
        registry,
        IdentityResolvedRegistry,
    ):
        estimate = registry.estimate_count(EntityCategory.PIG)

        adjusted = estimate.adjusted_expected_count

        aliases = len(registry.aliases)
        stale = estimate.stale_count

    return {
        "attempts": attempts,
        "correct": correct,
        "incorrect": incorrect,
        "retained": retained,
        "created": created,
        "ambiguous": ambiguous,
        "registry_size": len(registry.entities),
        "aliases": aliases,
        "stale": stale,
        "raw_count": raw,
        "adjusted_count": adjusted,
        "raw_error": abs(raw - count),
        "adjusted_error": abs(adjusted - count),
        "mean_raw_error": mean(raw_errors),
        "mean_adjusted_error": (
            mean(adjusted_errors) if adjusted_errors else mean(raw_errors)
        ),
        "median_latency": median(timings),
    }


def experiment(
    count=25,
    spacing=100,
    jitter=5,
    gap=10,
    cycles=20,
    margin=0.05,
    movement=0,
    crossing=False,
    seeds=(42, 123, 456),
):
    original_results = []
    resolved_results = []

    for seed in seeds:
        sequence = generate_sequence(
            count=count,
            spacing=spacing,
            jitter=jitter,
            gap=gap,
            cycles=cycles,
            seed=seed,
            movement=movement,
            crossing=crossing,
        )

        original = EntityRegistry()

        resolved = IdentityResolvedRegistry(
            IdentityResolutionConfig(
                global_margin=margin,
            )
        )

        original_results.append(
            evaluate(
                original,
                sequence,
                count,
            )
        )

        resolved_results.append(
            evaluate(
                resolved,
                sequence,
                count,
            )
        )

    print(f"Physical entities: {count}")
    print(f"Spacing: {spacing} px")
    print(f"Jitter: +/- {jitter} px")
    print(f"Gap: {gap} frames")
    print(f"Movement: +/- {movement} px")
    print(f"Crossing: {crossing}")
    print(f"Global margin: {margin}")
    print(f"Seeds: {len(seeds)}")

    for label, results in (
        ("ORIGINAL REGISTRY", original_results),
        ("RESOLVED REGISTRY", resolved_results),
    ):
        attempts = sum(item["attempts"] for item in results)

        correct = sum(item["correct"] for item in results)

        incorrect = sum(item["incorrect"] for item in results)

        retained = sum(item["retained"] for item in results)

        print(label)

        print(f"  Correct reuse: {correct / max(1, attempts):.2%}")

        print(f"  Original identity retention: {retained / max(1, attempts):.2%}")

        print(f"  Incorrect reuse: {incorrect}")

        print(
            f"  Reidentification precision: {correct / max(1, correct + incorrect):.2%}"
        )

        for key in (
            "created",
            "ambiguous",
            "registry_size",
            "aliases",
            "stale",
            "raw_count",
            "adjusted_count",
            "raw_error",
            "adjusted_error",
            "mean_raw_error",
            "mean_adjusted_error",
            "median_latency",
        ):
            value = mean(item[key] for item in results)

            print(f"  {key}: {value:.4f}")

    original_error = mean(item["mean_raw_error"] for item in original_results)

    resolved_error = mean(item["mean_adjusted_error"] for item in resolved_results)

    if original_error > 0:
        print(f"Count error reduction: {1 - resolved_error / original_error:.2%}")

    print()


def main():
    print("========== NOISE ROBUSTNESS ==========")

    for jitter in (
        0,
        5,
        10,
        15,
        20,
        30,
    ):
        experiment(jitter=jitter)

    print("========== DENSE SCENES ==========")

    for spacing in (
        30,
        40,
        50,
        75,
        100,
    ):
        experiment(
            spacing=spacing,
            jitter=10,
        )

    print("========== LONG OCCLUSIONS ==========")

    for gap in (
        10,
        60,
        119,
        120,
        240,
    ):
        experiment(
            gap=gap,
            jitter=5,
        )

    print("========== GLOBAL MARGIN ==========")

    for margin in (
        0.0,
        0.01,
        0.05,
        0.1,
    ):
        experiment(
            spacing=40,
            jitter=10,
            margin=margin,
        )

    print("========== MOVING ENTITIES ==========")

    for movement in (
        0,
        5,
        10,
        20,
        30,
    ):
        experiment(
            spacing=50,
            jitter=5,
            movement=movement,
        )

    print("========== IDENTITY CROSSING ==========")

    for spacing in (
        30,
        50,
        100,
    ):
        experiment(
            count=10,
            spacing=spacing,
            jitter=5,
            crossing=True,
        )


if __name__ == "__main__":
    main()
