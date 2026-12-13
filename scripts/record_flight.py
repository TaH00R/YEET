import argparse
import json
from pathlib import Path
from statistics import median
from time import sleep

import cv2

from yeet.capture.flight import record_flight
from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=4,
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=30,
    )

    parser.add_argument(
        "--countdown",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if args.countdown < 0:
        parser.error("Countdown must be nonnegative")

    if args.output.exists():
        parser.error("Output directory already exists")

    window = focus_game_window()

    print("Angry Birds focused", flush=True)

    for remaining in range(args.countdown, 0, -1):
        print(f"Recording in {remaining}...", flush=True)
        sleep(1)

    print("\aRECORDING", flush=True)

    recording = record_flight(
        lambda: capture_frame(window),
        args.duration,
        args.fps,
    )

    if not recording.frames:
        raise RuntimeError("No frames recorded")

    args.output.mkdir(parents=True)

    metadata = {
        "schema_version": 1,
        "width": recording.frames[0].image.shape[1],
        "height": recording.frames[0].image.shape[0],
        "duration": recording.duration,
        "fps": recording.fps,
        "frames": [],
    }

    for frame, timestamp in zip(
        recording.frames,
        recording.timestamps(),
        strict=True,
    ):
        filename = f"{frame.index:06d}.png"

        saved = cv2.imwrite(
            str(args.output / filename),
            frame.image,
        )

        if not saved:
            raise RuntimeError(f"Failed to save {filename}")

        metadata["frames"].append(
            {
                "index": frame.index,
                "filename": filename,
                "time": timestamp,
                "timestamp_ns": frame.timestamp_ns,
                "capture_duration_ns": frame.capture_duration_ns,
            }
        )

    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n========== FLIGHT RECORDING ==========")
    print(f"Frames:          {len(recording.frames)}")
    print(f"Duration:        {recording.duration:.4f} s")
    print(f"Effective FPS:   {recording.fps:.2f}")
    print(f"Memory:          {recording.memory_bytes / 1048576:.2f} MiB")
    print(
        f"Median capture:  "
        f"{median(f.capture_duration_ms for f in recording.frames):.3f} ms"
    )
    print(f"Output:          {args.output}")


if __name__ == "__main__":
    main()
