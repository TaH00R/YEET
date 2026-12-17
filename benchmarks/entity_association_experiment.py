from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.vision.association import associate_entities
from yeet.world.entities import EntityObservation
from yeet.world.geometry import BoundingBox


def observation(
    entity_id: int,
    x: int,
    y: int,
    size: int = 30,
) -> EntityObservation:
    bbox = BoundingBox(x, y, size, size)

    return EntityObservation(
        id=entity_id,
        center=bbox.center,
        bbox=bbox,
        score=0.95,
    )


def generate_scene(
    count: int,
    jitter: int,
    rng: Random,
):
    tracks = []
    detections = []

    for i in range(count):
        x = 100 + (i % 10) * 48
        y = 100 + (i // 10) * 48

        tracks.append(observation(i + 1, x, y))

        detections.append(
            observation(
                i + 1,
                x + rng.randint(-jitter, jitter),
                y + rng.randint(-jitter, jitter),
            )
        )

    rng.shuffle(detections)

    return tracks, detections


def experiment(
    count: int,
    jitter: int,
    iterations: int = 100,
):
    rng = Random(42)

    timings = []
    correct = 0
    matched = 0
    expected = count * iterations

    for _ in range(iterations):
        tracks, detections = generate_scene(
            count,
            jitter,
            rng,
        )

        start = perf_counter_ns()

        result = associate_entities(
            tracks,
            detections,
        )

        timings.append((perf_counter_ns() - start) / 1e6)

        matched += len(result.matches)

        for match in result.matches:
            track = tracks[match.track_index]
            detection = detections[match.detection_index]

            correct += track.id == detection.id

    latency = median(timings)

    print(f"Entities: {count}")
    print(f"Jitter: +/- {jitter} px")
    print(f"Median latency: {latency:.4f} ms")
    print(f"Match rate: {matched / expected:.2%}")
    print(f"Identity accuracy: {correct / expected:.2%}")
    print(f"Match precision: {correct / max(1, matched):.2%}")
    print(f"Entities/s: {expected / (sum(timings) / 1000):,.0f}")
    print()


def main():
    print("========== ENTITY ASSOCIATION ==========")

    for count in (5, 10, 25, 50, 100, 200):
        experiment(count, jitter=3)

    print("========== NOISE ROBUSTNESS ==========")

    for jitter in (0, 2, 5, 10, 15, 20, 25, 30):
        experiment(50, jitter=jitter)


if __name__ == "__main__":
    main()
