import argparse
import time

import numpy as np

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window


def benchmark_capture(
    iterations: int,
    warmup: int,
) -> None:
    window = focus_game_window()

    time.sleep(1)

    print("Warming up...", flush=True)

    for _ in range(warmup):
        capture_frame(window)

    latencies = []

    print("Benchmarking...", flush=True)

    benchmark_start = time.perf_counter_ns()

    for _ in range(iterations):
        start = time.perf_counter_ns()
        frame = capture_frame(window)
        end = time.perf_counter_ns()

        latencies.append((end - start) / 1_000_000)

    benchmark_end = time.perf_counter_ns()

    elapsed = (benchmark_end - benchmark_start) / 1_000_000_000

    samples = np.asarray(latencies, dtype=np.float64)

    print()
    print("========== YEET CAPTURE BENCHMARK ==========")
    print("Backend: grim + PPM + OpenCV")
    print(f"Resolution: {frame.shape[1]}x{frame.shape[0]}")
    print(f"Warmup frames: {warmup}")
    print(f"Measured frames: {iterations}")
    print(f"Frame memory: {frame.nbytes / 1024**2:.2f} MiB")
    print()
    print(f"Min:    {samples.min():.3f} ms")
    print(f"Mean:   {samples.mean():.3f} ms")
    print(f"P50:    {np.percentile(samples, 50):.3f} ms")
    print(f"P95:    {np.percentile(samples, 95):.3f} ms")
    print(f"P99:    {np.percentile(samples, 99):.3f} ms")
    print(f"Max:    {samples.max():.3f} ms")
    print(f"Stddev: {samples.std():.3f} ms")
    print()
    print(f"Total duration: {elapsed:.3f} s")
    print(f"Sustained FPS:  {iterations / elapsed:.3f}")
    print("============================================")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    if args.warmup < 0:
        parser.error("Warmup must be non-negative")

    benchmark_capture(args.iterations, args.warmup)


if __name__ == "__main__":
    main()
