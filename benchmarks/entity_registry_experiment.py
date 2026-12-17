from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.world.geometry import BoundingBox
from yeet.world.registry import (
    EntityCategory,
    EntityRegistry,
    RegistryConfig,
    RegistryObservation,
    TrackKey,
)


def observation(
    track_id,
    x,
    y,
    category=EntityCategory.PIG,
):
    bbox = BoundingBox(
        round(x),
        round(y),
        30,
        30,
    )

    return RegistryObservation(
        key=TrackKey(category, track_id),
        position=bbox.center,
        bbox=bbox,
    )


def update(registry, observations, frame, **kwargs):
    return registry.update(
        observations=observations,
        active_tracks=[obs.key for obs in observations],
        frame=frame,
        **kwargs,
    )


def reidentification_experiment(
    count=25,
    spacing=100,
    jitter=5,
    gap=10,
    cycles=20,
    margin=0.1,
    seed=42,
):
    rng = Random(seed)

    registry = EntityRegistry(
        RegistryConfig(
            ambiguity_margin=margin,
        )
    )

    positions = [
        (
            100 + (i % 10) * spacing,
            100 + (i // 10) * spacing,
        )
        for i in range(count)
    ]

    frame = 1
    next_track_id = 1

    observations = []
    ground_truth = {}

    for i, (x, y) in enumerate(positions):
        obs = observation(
            next_track_id,
            x,
            y,
        )

        observations.append(obs)
        ground_truth[obs.key] = i

        next_track_id += 1

    update(
        registry,
        observations,
        frame,
    )

    identity_map = {
        entity.id: ground_truth[entity.current_track] for entity in registry.entities
    }

    original_ids = {truth: entity_id for entity_id, truth in identity_map.items()}

    attempts = 0
    recovered = 0
    original_recovered = 0
    incorrect = 0
    ambiguous = 0
    new_entities = 0

    timings = []

    for _ in range(cycles):
        frame += gap

        update(
            registry,
            [],
            frame,
        )

        frame += 1

        observations = []
        ground_truth = {}

        for i, (x, y) in enumerate(positions):
            obs = observation(
                next_track_id,
                x + rng.randint(-jitter, jitter),
                y + rng.randint(-jitter, jitter),
            )

            observations.append(obs)
            ground_truth[obs.key] = i

            next_track_id += 1

        rng.shuffle(observations)

        start = perf_counter_ns()

        result = update(
            registry,
            observations,
            frame,
        )

        timings.append((perf_counter_ns() - start) / 1e6)

        attempts += len(observations)
        ambiguous += len(result.ambiguous)
        new_entities += len(result.created)

        for match in result.reidentified:
            actual = ground_truth[match.new_track]

            if identity_map[match.entity_id] == actual:
                recovered += 1
            else:
                incorrect += 1

            if original_ids[actual] == match.entity_id:
                original_recovered += 1

        for entity_id in result.created:
            entity = registry.get(entity_id)

            identity_map[entity_id] = ground_truth[entity.current_track]

    distribution = registry.snapshot().count(EntityCategory.PIG)

    expected = distribution.expected_count

    print(f"Physical entities: {count}")
    print(f"Spacing: {spacing} px")
    print(f"Jitter: +/- {jitter} px")
    print(f"Observation gap: {gap} frames")
    print(f"Cycles: {cycles}")
    print(f"Ambiguity margin: {margin:.2f}")
    print(f"Attempts: {attempts}")
    print(f"Correct reidentifications: {recovered}")
    print(f"Incorrect reidentifications: {incorrect}")

    print(f"Correct reuse rate: {recovered / max(1, attempts):.2%}")

    print(f"Original identity retention: {original_recovered / max(1, attempts):.2%}")

    print(
        f"Reidentification precision: {recovered / max(1, recovered + incorrect):.2%}"
    )

    print(f"Ambiguity events: {ambiguous}")
    print(f"Additional identities: {new_entities}")
    print(f"Registry size: {len(registry.entities)}")
    print(f"Expected count: {expected:.4f}")

    print(f"Expected count error: {abs(expected - count):.4f}")

    print(f"Median reacquisition: {median(timings):.4f} ms")

    print()


def evidence_epoch_experiment():
    for epoch_length in (1, 2, 5, 10, 20, 100):
        registry = EntityRegistry()

        obs = observation(1, 100, 100)

        for frame in range(1, 101):
            epoch = (frame - 1) // epoch_length

            update(
                registry,
                [obs],
                frame,
                evidence_epoch=epoch,
            )

        entity = registry.get(1)

        print(
            f"Epoch length: {epoch_length:3d} | "
            f"Physical observations: "
            f"{entity.observation_count:3d} | "
            f"Bayesian updates: "
            f"{entity.belief.observations:3d} | "
            f"Existence: {entity.probability:.4%}"
        )


def destruction_experiment():
    registry = EntityRegistry()

    observations = [
        observation(1, 100, 100),
        observation(2, 200, 100),
        observation(3, 300, 100),
    ]

    for frame in range(1, 4):
        update(
            registry,
            observations,
            frame,
        )

    initial = registry.snapshot().count(EntityCategory.PIG)

    print(f"Initial expected count: {initial.expected_count:.6f}")

    update(
        registry,
        observations[:2],
        4,
    )

    detached = registry.snapshot().count(EntityCategory.PIG)

    print(f"After track expiration: {detached.expected_count:.6f}")

    for index in range(1, 4):
        entity = registry.destruction_evidence(
            3,
            reliability=1.0,
        )

        print(f"Destruction evidence {index}: {entity.probability:.6%}")

    registry.confirm_destroyed(3)

    final = registry.snapshot().count(EntityCategory.PIG)

    print(f"After confirmed destruction: {final.expected_count:.6f}")


def update_performance():
    for count in (5, 10, 25, 50, 100, 200, 500):
        registry = EntityRegistry()

        observations = [
            observation(
                i + 1,
                100 + (i % 10) * 60,
                100 + (i // 10) * 60,
            )
            for i in range(count)
        ]

        timings = []

        for frame in range(1, 201):
            start = perf_counter_ns()

            update(
                registry,
                observations,
                frame,
                evidence_epoch=frame // 5,
            )

            timings.append((perf_counter_ns() - start) / 1e6)

        latency = median(timings[20:])

        print(
            f"Entities: {count:4d} | "
            f"Median: {latency:.4f} ms | "
            f"Updates/s: "
            f"{count * 1000 / latency:,.0f}"
        )


def main():
    print("========== REIDENTIFICATION NOISE ==========")

    for jitter in (0, 5, 10, 15, 20, 30):
        reidentification_experiment(
            jitter=jitter,
        )

    print("========== SPATIAL AMBIGUITY ==========")

    for spacing in (30, 40, 50, 75, 100):
        reidentification_experiment(
            spacing=spacing,
            jitter=10,
        )

    print("========== TEMPORAL GATING ==========")

    for gap in (1, 5, 10, 30, 60, 119, 120):
        reidentification_experiment(
            gap=gap,
        )

    print("========== AMBIGUITY MARGIN ==========")

    for margin in (0.0, 0.05, 0.1, 0.2, 0.3):
        reidentification_experiment(
            spacing=40,
            jitter=10,
            margin=margin,
        )

    print("========== EVIDENCE EPOCHS ==========")
    evidence_epoch_experiment()

    print("========== DESTRUCTION ==========")
    destruction_experiment()

    print("========== REGISTRY PERFORMANCE ==========")
    update_performance()


if __name__ == "__main__":
    main()
