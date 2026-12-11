import subprocess
import time

import cv2
import numpy as np

from yeet.capture.window import (
    focus_game_window,
    is_game_focused,
)


def benchmark_format(name, options, window, iterations=100):
    command = ["grim", *options, "-g", window.geometry, "-"]

    focus_times = []
    capture_times = []
    decode_times = []
    total_times = []
    encoded_sizes = []

    for _ in range(10):
        result = subprocess.run(
            command,
            capture_output=True,
            check=True,
            timeout=5,
        )

        cv2.imdecode(
            np.frombuffer(result.stdout, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

    for _ in range(iterations):
        start = time.perf_counter_ns()

        if not is_game_focused(window):
            raise RuntimeError("Game lost focus")

        after_focus = time.perf_counter_ns()

        result = subprocess.run(
            command,
            capture_output=True,
            check=True,
            timeout=5,
        )

        after_capture = time.perf_counter_ns()

        frame = cv2.imdecode(
            np.frombuffer(result.stdout, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

        after_decode = time.perf_counter_ns()

        if frame is None:
            raise RuntimeError("Failed to decode frame")

        focus_times.append((after_focus - start) / 1e6)
        capture_times.append((after_capture - after_focus) / 1e6)
        decode_times.append((after_decode - after_capture) / 1e6)
        total_times.append((after_decode - start) / 1e6)
        encoded_sizes.append(len(result.stdout))

    samples = np.asarray(total_times)

    print(f"\n========== {name} ==========")
    print(f"Resolution: {frame.shape[1]}x{frame.shape[0]}")
    print(f"Frames: {iterations}")
    print(f"Focus verification: {np.mean(focus_times):.3f} ms")
    print(f"Capture subprocess: {np.mean(capture_times):.3f} ms")
    print(f"Image decoding:     {np.mean(decode_times):.3f} ms")
    print(f"Encoded frame size: {np.mean(encoded_sizes) / 1024**2:.3f} MiB")
    print(f"Mean:   {samples.mean():.3f} ms")
    print(f"Min:    {samples.min():.3f} ms")
    print(f"P50:    {np.percentile(samples, 50):.3f} ms")
    print(f"P95:    {np.percentile(samples, 95):.3f} ms")
    print(f"P99:    {np.percentile(samples, 99):.3f} ms")
    print(f"Max:    {samples.max():.3f} ms")
    print(f"Stddev: {samples.std():.3f} ms")
    print(f"Estimated FPS: {1000 / samples.mean():.3f}")


def main():
    window = focus_game_window()

    time.sleep(1)

    formats = [
        ("PNG DEFAULT", ["-t", "png"]),
        ("PNG LEVEL 0", ["-t", "png", "-l", "0"]),
        ("PPM", ["-t", "ppm"]),
    ]

    for name, options in formats:
        print(f"\nBenchmarking {name}...", flush=True)
        benchmark_format(name, options, window)


if __name__ == "__main__":
    main()
