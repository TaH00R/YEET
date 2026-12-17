from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.world.inventory import BirdInventory


def report(inventory, label):
    snapshot = inventory.snapshot()

    print(label)

    print(
        f"  Initial: {snapshot.initial_count} | "
        f"Available: {snapshot.available_count} | "
        f"Consumed: {snapshot.consumed_count} | "
        f"Spent: {snapshot.spent_count}"
    )

    print(
        "  States: "
        + ", ".join(f"{bird.id}:{bird.state.value}" for bird in snapshot.birds)
    )

    print(f"  Exhausted: {snapshot.exhausted} | Finished: {snapshot.finished}")


def lifecycle_experiment():
    inventory = BirdInventory(4)

    report(inventory, "INITIAL SCENE")

    for i in range(4):
        shot = f"shot-{i + 1}"

        if i:
            inventory.load_next(f"load-{i}")

        inventory.confirm_launch(
            shot,
            f"launch-{i}",
        )

        report(
            inventory,
            f"SHOT {i + 1} LAUNCHED",
        )

        inventory.confirm_flight(
            shot,
            f"flight-{i}",
        )

        inventory.complete_shot(
            shot,
            f"complete-{i}",
        )

        report(
            inventory,
            f"SHOT {i + 1} COMPLETED",
        )

    assert inventory.snapshot().finished

    print()


def duplicate_experiment(
    repetitions=100000,
):
    inventory = BirdInventory(5)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    timings = []

    applied = 0

    for _ in range(repetitions):
        start = perf_counter_ns()

        result = inventory.confirm_launch(
            "shot-1",
            "launch-1",
        )

        timings.append((perf_counter_ns() - start) / 1000.0)

        applied += result.applied

    snapshot = inventory.snapshot()

    assert snapshot.available_count == 4
    assert inventory.revision == 1
    assert applied == 0

    latency = median(timings)

    print(f"Duplicate events: {repetitions:,}")
    print(f"Duplicate events applied: {applied}")
    print(f"Duplicate events rejected: {repetitions - applied:,}")

    print(f"Remaining birds: {snapshot.available_count}")

    print(f"Median replay latency: {latency:.4f} us")

    print(f"Equivalent median throughput: {1e6 / latency:,.0f} events/s")

    print()


def detector_noise_experiment(
    frames=1000,
    dropout=0.5,
    false_positive_rate=0.1,
    seed=42,
):
    rng = Random(seed)
    inventory = BirdInventory(5)

    errors = []
    disagreements = 0

    for frame in range(frames):
        if frame in (100, 300, 500):
            shot = f"shot-{frame}"

            inventory.confirm_launch(
                shot,
                f"launch-{frame}",
            )

            inventory.complete_shot(
                shot,
                f"complete-{frame}",
            )

            inventory.load_next(
                f"load-{frame}",
            )

        actual = 5 - int(frame >= 100) - int(frame >= 300) - int(frame >= 500)

        observed = sum(rng.random() >= dropout for _ in range(actual))

        observed += rng.random() < false_positive_rate

        reconciliation = inventory.reconcile(observed)

        disagreements += not reconciliation.consistent

        errors.append(abs(observed - actual))

        assert inventory.snapshot().available_count == actual

    print(f"Frames: {frames}")
    print(f"Dropout: {dropout:.0%}")

    print(f"False-positive rate: {false_positive_rate:.0%}")

    print(f"Detection disagreements: {disagreements}")

    print(f"Raw detection MAE: {sum(errors) / frames:.6f}")

    print("Inventory count MAE: 0.000000")

    print(f"Final available birds: {inventory.snapshot().available_count}")

    print()


def randomized_experiment(
    levels=1000,
    seed=42,
):
    rng = Random(seed)

    total_shots = 0
    total_birds = 0

    duplicate_events = 0
    missed_flights = 0

    timings = []

    for level in range(levels):
        count = rng.randint(1, 10)

        inventory = BirdInventory(count)

        total_birds += count

        for i in range(count):
            start = perf_counter_ns()

            shot = f"{level}-shot-{i}"

            if i:
                inventory.load_next(f"load-{i}")

            inventory.confirm_launch(
                shot,
                f"launch-{i}",
            )

            for _ in range(rng.randint(0, 10)):
                duplicate = inventory.confirm_launch(
                    shot,
                    f"launch-{i}",
                )

                assert not duplicate.applied
                duplicate_events += 1

            if rng.random() < 0.7:
                inventory.confirm_flight(
                    shot,
                    f"flight-{i}",
                )
            else:
                missed_flights += 1

            snapshot = inventory.complete_shot(
                shot,
                f"complete-{i}",
            ).snapshot

            total_shots += 1

            timings.append((perf_counter_ns() - start) / 1000.0)

            assert snapshot.available_count + snapshot.consumed_count == count

            assert snapshot.available_count == (count - i - 1)

        assert inventory.snapshot().finished

    assert total_shots == total_birds

    print(f"Simulated levels: {levels:,}")
    print(f"Initial birds: {total_birds:,}")
    print(f"Completed shots: {total_shots:,}")

    print(f"Duplicate events: {duplicate_events:,}")

    print(f"Missed flight detections: {missed_flights:,}")

    print("Inventory invariant violations: 0")

    print(f"Median complete shot bookkeeping: {median(timings):.4f} us")

    print()


def main():
    print("========== INVENTORY LIFECYCLE ==========")
    lifecycle_experiment()

    print("========== EVENT IDEMPOTENCY ==========")
    duplicate_experiment()

    print("========== DETECTOR NOISE ==========")

    for dropout in (
        0.0,
        0.1,
        0.3,
        0.5,
        0.7,
        0.9,
    ):
        detector_noise_experiment(
            dropout=dropout,
        )

    print("========== RANDOMIZED LEVELS ==========")
    randomized_experiment()


if __name__ == "__main__":
    main()
