from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.vision.tracking import (
    EntityTracker,
    TrackingConfig,
)
from yeet.world.entities import EntityObservation
from yeet.world.geometry import BoundingBox


def observation(entity_id, x, y):
    bbox = BoundingBox(x, y, 30, 30)

    return EntityObservation(
        id=entity_id,
        center=bbox.center,
        bbox=bbox,
        score=0.95,
    )


def experiment(
    count=50,
    frames=500,
    jitter=5,
    dropout=0.1,
):
    rng = Random(42)
    tracker = EntityTracker()

    positions = {
        i + 1: (
            100 + (i % 10) * 48,
            100 + (i // 10) * 48,
        )
        for i in range(count)
    }

    identities = {}
    timings = []

    switches = 0
    fragmentation = 0
    observed = 0
    covered = 0
    false_tracks = 0
    recovered = 0
    created = 0
    lost = 0

    for frame in range(frames):
        detections = []

        for entity_id, (x, y) in positions.items():
            if frame >= 2 and rng.random() < dropout:
                continue

            detections.append(
                observation(
                    entity_id,
                    x + rng.randint(-jitter, jitter),
                    y + rng.randint(-jitter, jitter),
                )
            )

        rng.shuffle(detections)

        start = perf_counter_ns()
        result = tracker.update(detections)

        timings.append((perf_counter_ns() - start) / 1e6)

        recovered += len(result.recovered)
        created += len(result.created)
        lost += len(result.lost)

        represented = set()

        for track in result.tracks:
            if not track.established:
                continue

            entity_id = track.observation.id

            if entity_id in represented:
                false_tracks += 1

            represented.add(entity_id)

        covered += len(represented)

        for track in result.visible:
            entity_id = track.observation.id
            observed += 1

            previous = identities.get(entity_id)

            if previous is not None and previous != track.id:
                switches += 1

                if track.id in result.created:
                    fragmentation += 1

            identities[entity_id] = track.id

    print(f"Entities: {count}")
    print(f"Frames: {frames}")
    print(f"Jitter: +/- {jitter} px")
    print(f"Dropout: {dropout:.0%}")
    print(f"Median latency: {median(timings):.4f} ms")
    print(f"Track coverage: {covered / (count * frames):.2%}")
    print(f"Identity switches: {switches}")
    print(f"Track fragmentation: {fragmentation}")
    print(f"Duplicate established tracks: {false_tracks}")
    print(f"Recovered tracks: {recovered}")
    print(f"Created tracks: {created}")
    print(f"Lost tracks: {lost}")
    print(f"Visible observations: {observed}")
    print()


def occlusion_experiment():
    print("========== OCCLUSION RECOVERY ==========")

    for length in range(1, 11):
        tracker = EntityTracker(TrackingConfig(max_misses=5))

        tracker.update([observation(1, 100, 100)])
        result = tracker.update([observation(1, 100, 100)])

        original_id = result.tracks[0].id

        for _ in range(length):
            tracker.update([])

        result = tracker.update(
            [
                observation(999, 102, 101),
            ]
        )

        preserved = result.tracks[0].id == original_id

        print(f"Missing frames: {length:2d} | Identity preserved: {preserved}")


def main():
    print("========== TRACKING PERFORMANCE ==========")

    for count in (5, 10, 25, 50, 100, 200):
        experiment(count=count, frames=200)

    print("========== DETECTION DROPOUT ==========")

    for dropout in (
        0.0,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
    ):
        experiment(dropout=dropout)

    print("========== TRACKING NOISE ==========")

    for jitter in (0, 5, 10, 15, 20, 25, 30):
        experiment(jitter=jitter)

    occlusion_experiment()


if __name__ == "__main__":
    main()
