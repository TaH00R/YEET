from dataclasses import replace
from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.terrain import (
    DEFAULT_CONFIG,
    TerrainSegmenter,
)
from yeet.world.geometry import Point
from yeet.world.terrain import TerrainMap

SKY = (140, 200, 240)
GROUND = (145, 100, 55)
GRASS = (85, 150, 50)


def generate_scene(
    width=1920,
    height=1080,
    platforms=False,
    noise=0.0,
    seed=42,
):
    rng = np.random.default_rng(seed)

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    image[:, :] = SKY

    ground = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    points = np.array(
        [
            [0, int(height * 0.82)],
            [int(width * 0.25), int(height * 0.82)],
            [int(width * 0.40), int(height * 0.57)],
            [int(width * 0.52), int(height * 0.57)],
            [int(width * 0.67), int(height * 0.82)],
            [width - 1, int(height * 0.82)],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.int32,
    )

    cv2.fillPoly(
        ground,
        [points],
        1,
    )

    image[ground != 0] = GROUND

    profile = np.argmax(
        ground,
        axis=0,
    )

    for x, y in enumerate(profile):
        image[y : min(height, y + 4), x] = GRASS

    truth = ground.copy()

    if platforms:
        x0 = int(width * 0.72)
        x1 = int(width * 0.90)
        y0 = int(height * 0.55)
        y1 = y0 + max(8, int(height * 0.025))

        image[y0:y1, x0:x1] = GROUND
        truth[y0:y1, x0:x1] = 1

    if noise:
        affected = rng.random((height, width)) < noise

        false_negative = affected & (truth != 0)

        false_positive = affected & (truth == 0)

        image[false_negative] = SKY
        image[false_positive] = GROUND

    return image, truth, ground


def segmentation_metrics(
    predicted,
    truth,
):
    predicted = predicted != 0
    truth = truth != 0

    tp = int(np.count_nonzero(predicted & truth))

    fp = int(np.count_nonzero(predicted & ~truth))

    fn = int(np.count_nonzero(~predicted & truth))

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)

    iou = tp / max(1, tp + fp + fn)

    f1 = 2 * precision * recall / max(1e-12, precision + recall)

    return precision, recall, iou, f1


def profile_metrics(
    terrain,
    ground,
):
    expected = np.argmax(
        ground,
        axis=0,
    )

    errors = []

    for x, actual in enumerate(terrain.ground_profile):
        if actual is not None:
            errors.append(abs(actual - expected[x]))

    coverage = len(errors) / terrain.width

    mae = float(np.mean(errors)) if errors else float("inf")

    return mae, coverage


def reconstruction_experiment(
    width=1280,
    height=720,
    noise=0.0,
    platforms=False,
):
    image, truth, ground = generate_scene(
        width=width,
        height=height,
        noise=noise,
        platforms=platforms,
    )

    segmenter = TerrainSegmenter(
        replace(
            DEFAULT_CONFIG,
            include_platforms=platforms,
        )
    )

    start = perf_counter_ns()

    result = segmenter.reconstruct(image)

    latency = (perf_counter_ns() - start) / 1e6

    precision, recall, iou, f1 = segmentation_metrics(
        result.terrain.mask,
        truth,
    )

    mae, coverage = profile_metrics(
        result.terrain,
        ground,
    )

    print(f"Resolution: {width}x{height}")
    print(f"Noise: {noise:.2%}")
    print(f"Platforms: {platforms}")
    print(f"Precision: {precision:.4%}")
    print(f"Recall: {recall:.4%}")
    print(f"IoU: {iou:.4%}")
    print(f"F1: {f1:.4%}")
    print(f"Ground profile MAE: {mae:.4f} px")
    print(f"Profile coverage: {coverage:.4%}")

    print(f"Accepted components: {result.accepted_components}")

    print(f"Rejected components: {result.rejected_components}")

    print(f"Reconstruction: {latency:.4f} ms")
    print()


def tunneling_experiment(
    trials=1000,
    seed=42,
):
    rng = np.random.default_rng(seed)

    mask = np.zeros(
        (200, 400),
        dtype=np.uint8,
    )

    mask[:, 200] = 1

    terrain = TerrainMap(mask)

    endpoint_detected = 0
    swept_detected = 0

    timings = []

    for _ in range(trials):
        start = Point(
            float(rng.integers(10, 190)),
            float(rng.integers(10, 190)),
        )

        end = Point(
            float(rng.integers(210, 390)),
            float(rng.integers(10, 190)),
        )

        endpoint_detected += bool(terrain.occupied(start) or terrain.occupied(end))

        begin = perf_counter_ns()

        result = terrain.segment_collision(
            start,
            end,
        )

        timings.append((perf_counter_ns() - begin) / 1000.0)

        swept_detected += result.blocked

    print(f"Crossing segments: {trials}")
    print(f"Endpoint collisions: {endpoint_detected}")
    print(f"Swept collisions: {swept_detected}")

    print(f"Missed swept collisions: {trials - swept_detected}")

    print(f"Median swept collision: {median(timings):.4f} us")

    print()


def trajectory_experiment():
    _, mask, ground = generate_scene(
        width=640,
        height=360,
    )

    terrain = TerrainMap(
        mask,
        ground_mask=ground,
    )

    for peak in (30, 60, 90, 120, 150, 180):
        points = []

        for t in np.linspace(0.0, 1.0, 101):
            x = 30.0 + 580.0 * t

            y = (1.0 - t) ** 2 * 250.0 + 2.0 * t * (1.0 - t) * peak + t**2 * 250.0

            points.append(Point(float(x), float(y)))

        timings = []

        for _ in range(30):
            start = perf_counter_ns()

            result = terrain.trajectory_collision(
                points,
                radius=8.0,
            )

            timings.append((perf_counter_ns() - start) / 1e6)

        print(
            f"Control height: {peak:3d} | "
            f"Status: {result.status.value:9s} | "
            f"Median: {median(timings):.4f} ms"
        )

        if result.position is not None:
            print(f"  Collision: ({result.position.x:.2f}, {result.position.y:.2f})")

    print()


def reconstruction_performance():
    segmenter = TerrainSegmenter()

    for width, height in (
        (640, 360),
        (1280, 720),
        (1920, 1080),
        (2560, 1440),
    ):
        image, _, _ = generate_scene(
            width=width,
            height=height,
        )

        timings = []

        for index in range(25):
            start = perf_counter_ns()

            segmenter.reconstruct(image)

            elapsed = (perf_counter_ns() - start) / 1e6

            if index >= 5:
                timings.append(elapsed)

        latency = median(timings)

        throughput = width * height / latency / 1000.0

        print(
            f"{width}x{height} | "
            f"Median: {latency:.4f} ms | "
            f"Throughput: {throughput:.2f} MP/s"
        )


def main():
    print("========== CLEAN RECONSTRUCTION ==========")

    reconstruction_experiment()

    reconstruction_experiment(platforms=True)

    print("========== NOISE ROBUSTNESS ==========")

    for noise in (
        0.001,
        0.005,
        0.01,
        0.03,
        0.05,
        0.1,
    ):
        reconstruction_experiment(
            noise=noise,
        )

    print("========== COLLISION TUNNELING ==========")
    tunneling_experiment()

    print("========== TRAJECTORY COLLISION ==========")
    trajectory_experiment()

    print("========== RECONSTRUCTION PERFORMANCE ==========")
    reconstruction_performance()


if __name__ == "__main__":
    main()
