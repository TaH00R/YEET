from math import fsum
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.world.entities import EntityObservation
from yeet.world.geometry import BoundingBox
from yeet.world.persistent import PersistentWorldModel
from yeet.world.registry import EntityCategory


def observation(
    entity_id,
    x,
    y,
    size=30,
):
    bbox = BoundingBox(
        round(x),
        round(y),
        size,
        size,
    )

    return EntityObservation(
        id=entity_id,
        center=bbox.center,
        bbox=bbox,
        score=0.95,
    )


def report(snapshot, label):
    print(label)
    print(f"  Frame: {snapshot.frame}")

    for category in EntityCategory:
        estimate = snapshot.count(category)

        print(
            f"  {category.value.upper()}: "
            f"raw={snapshot.raw_detected_count(category)} | "
            f"visible={estimate.visible_count} | "
            f"registered={estimate.registry_count} | "
            f"estimated={estimate.adjusted_expected_count:.4f}"
        )

    print(f"  Hidden: {len(snapshot.hidden)}")
    print(f"  Dormant: {len(snapshot.dormant)}")
    print(f"  Destroyed: {len(snapshot.destroyed)}")


def gameplay_experiment():
    world = PersistentWorldModel()

    pigs = [
        observation(1, 500, 200),
        observation(2, 600, 200),
        observation(3, 700, 200),
    ]

    birds = [
        observation(1, 100, 400),
        observation(2, 50, 400),
    ]

    blocks = [
        observation(
            i + 1,
            450 + (i % 5) * 60,
            250 + (i // 5) * 40,
            size=35,
        )
        for i in range(15)
    ]

    for _ in range(20):
        snapshot = world.update(
            pigs=pigs,
            birds=birds,
            blocks=blocks,
        ).snapshot

    report(snapshot, "BEFORE SHOT")

    target = max(
        snapshot.pigs,
        key=lambda entity: entity.position.x,
    )

    target_id = target.id

    for frame in range(1, 9):
        moving_blocks = [
            observation(
                block.id,
                block.bbox.x + frame * 2,
                block.bbox.y + frame * 4,
                size=35,
            )
            for block in blocks[:10]
        ]

        snapshot = world.update(
            pigs=pigs[:1],
            birds=[
                observation(
                    1,
                    100 + frame * 20,
                    400 - frame * 10,
                ),
                birds[1],
            ],
            blocks=moving_blocks,
        ).snapshot

    report(snapshot, "DURING COLLISION")

    applied = world.destruction_evidence(
        target_id,
        event_id="shot-1-impact",
        reliability=1.0,
    )

    duplicate = world.destruction_evidence(
        target_id,
        event_id="shot-1-impact",
        reliability=1.0,
    )

    print(f"  Destruction evidence applied: {applied}")
    print(f"  Duplicate evidence applied: {duplicate}")

    snapshot = world.confirm_destroyed(target_id)

    report(snapshot, "CONFIRMED ELIMINATION")

    for _ in range(20):
        snapshot = world.update(
            pigs=pigs[:2],
            birds=birds[1:],
            blocks=blocks[:10],
        ).snapshot

    report(snapshot, "AFTER SETTLING")

    assert snapshot.visible_pigs == 2
    assert len(snapshot.destroyed) == 1

    assert snapshot.get(target_id).destroyed

    print()


def occlusion_experiment():
    for gap in (
        1,
        5,
        10,
        15,
        30,
        60,
        119,
        150,
    ):
        world = PersistentWorldModel()

        pig = observation(1, 500, 200)

        for _ in range(20):
            snapshot = world.update(pigs=[pig]).snapshot

        original_id = snapshot.pigs[0].id

        for _ in range(gap):
            snapshot = world.update().snapshot

        hidden_count = snapshot.estimated_pigs

        dormant = len(snapshot.dormant)

        reidentified = 0
        created = 0

        for _ in range(3):
            result = world.update(pigs=[observation(99, 502, 201)])

            reidentified += result.reidentification_count

            created += len(result.created)

        snapshot = result.snapshot

        visible = [entity for entity in snapshot.pigs if entity.visible]

        retained = len(visible) == 1 and visible[0].id == original_id

        print(
            f"Gap: {gap:3d} | "
            f"Retained ID: {retained!s:5s} | "
            f"Dormant: {dormant} | "
            f"Hidden estimate: {hidden_count:.4f} | "
            f"Recovered estimate: "
            f"{snapshot.estimated_pigs:.4f} | "
            f"Reidentified: {reidentified} | "
            f"Created: {created}"
        )

    print()


def dropout_experiment(
    count=10,
    dropout=0.3,
    jitter=5,
    frames=300,
    seed=42,
):
    rng = Random(seed)

    world = PersistentWorldModel()

    positions = [
        (
            400 + (i % 5) * 80,
            150 + (i // 5) * 80,
        )
        for i in range(count)
    ]

    raw_errors = []
    estimated_errors = []
    timings = []

    peak_registry = 0
    reidentifications = 0
    ambiguity_events = 0

    for frame in range(frames):
        pigs = []

        for i, (x, y) in enumerate(positions):
            if frame >= 20 and rng.random() < dropout:
                continue

            pigs.append(
                observation(
                    i + 1,
                    x + rng.randint(-jitter, jitter),
                    y + rng.randint(-jitter, jitter),
                )
            )

        rng.shuffle(pigs)

        start = perf_counter_ns()

        result = world.update(pigs=pigs)

        elapsed = (perf_counter_ns() - start) / 1e6

        snapshot = result.snapshot

        if frame < 20:
            continue

        timings.append(elapsed)

        raw_errors.append(abs(snapshot.raw_detected_pigs - count))

        estimated_errors.append(abs(snapshot.estimated_pigs - count))

        peak_registry = max(
            peak_registry,
            snapshot.pig_count.registry_count,
        )

        reidentifications += result.reidentification_count

        ambiguity_events += result.ambiguity_count

    raw_error = fsum(raw_errors) / len(raw_errors)

    estimated_error = fsum(estimated_errors) / len(estimated_errors)

    print(f"Physical pigs: {count}")
    print(f"Dropout: {dropout:.0%}")
    print(f"Jitter: +/- {jitter} px")

    print(f"Raw count MAE: {raw_error:.6f}")

    print(f"Persistent count MAE: {estimated_error:.6f}")

    if raw_error > 0.0:
        print(f"Count error reduction: {1.0 - estimated_error / raw_error:.2%}")

    print(f"Peak registry size: {peak_registry}")
    print(f"Reidentifications: {reidentifications}")
    print(f"Ambiguity events: {ambiguity_events}")

    print(f"Median update: {median(timings):.4f} ms")

    print()


def performance_experiment(
    pigs_count,
    birds_count,
    blocks_count,
    frames=150,
):
    world = PersistentWorldModel()

    pigs = [
        observation(
            i + 1,
            400 + (i % 10) * 80,
            100 + (i // 10) * 80,
        )
        for i in range(pigs_count)
    ]

    birds = [
        observation(
            i + 1,
            100 + i * 80,
            600,
        )
        for i in range(birds_count)
    ]

    blocks = [
        observation(
            i + 1,
            400 + (i % 10) * 60,
            300 + (i // 10) * 60,
            size=35,
        )
        for i in range(blocks_count)
    ]

    timings = []

    for frame in range(frames):
        start = perf_counter_ns()

        snapshot = world.update(
            pigs=pigs,
            birds=birds,
            blocks=blocks,
        ).snapshot

        elapsed = (perf_counter_ns() - start) / 1e6

        if frame >= 20:
            timings.append(elapsed)

    count = pigs_count + birds_count + blocks_count

    latency = median(timings)

    ordered = sorted(timings)

    p95 = ordered[int(0.95 * (len(ordered) - 1))]

    print(
        f"Pigs: {pigs_count:2d} | "
        f"Birds: {birds_count:2d} | "
        f"Blocks: {blocks_count:3d} | "
        f"Total: {count:3d}"
    )

    print(f"  Median: {latency:.4f} ms | P95: {p95:.4f} ms")

    print(f"  World updates/s: {1000 / latency:,.0f}")

    print(f"  Registry size: {len(snapshot.entities)}")

    print()


def main():
    print("========== SIMULATED GAMEPLAY ==========")
    gameplay_experiment()

    print("========== OCCLUSION RECOVERY ==========")
    occlusion_experiment()

    print("========== DETECTION DROPOUT ==========")

    for dropout in (
        0.0,
        0.1,
        0.3,
        0.5,
        0.7,
    ):
        dropout_experiment(
            dropout=dropout,
        )

    print("========== WORLD MODEL PERFORMANCE ==========")

    for pigs, birds, blocks in (
        (3, 4, 10),
        (5, 4, 25),
        (10, 5, 50),
        (15, 5, 100),
        (25, 5, 200),
    ):
        performance_experiment(
            pigs,
            birds,
            blocks,
        )


if __name__ == "__main__":
    main()
