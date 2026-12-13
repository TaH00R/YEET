import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from math import cos, hypot, isfinite, radians, sin
from pathlib import Path
from statistics import median
from time import sleep

import cv2

from yeet.capture.flight import record_flight
from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
    Point,
)
from yeet.control.timed_mouse import TimedMouseController


def execute_launch(mouse, anchor, release, delay):
    sleep(delay)

    mouse.drag(
        start=anchor,
        end=release,
        duration=0.5,
        steps=10,
        hold=0.3,
    )

    event = mouse.last_release

    if event is None:
        raise RuntimeError("Launch release was not recorded")

    return event


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--anchor",
        nargs=2,
        type=float,
        required=True,
    )

    parser.add_argument(
        "--distance",
        type=float,
        default=60,
    )

    parser.add_argument(
        "--angle",
        type=float,
        default=45,
    )

    parser.add_argument(
        "--scale",
        nargs=2,
        type=float,
        required=True,
    )

    parser.add_argument(
        "--offset",
        nargs=2,
        type=float,
        default=[0, 0],
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=6,
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=30,
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists")

    if not isfinite(args.distance) or args.distance <= 0:
        parser.error("Distance must be finite and positive")

    if not isfinite(args.angle) or not -90 <= args.angle <= 90:
        parser.error("Angle must be between -90 and 90 degrees")

    if not isfinite(args.delay) or args.delay < 0:
        parser.error("Delay must be finite and nonnegative")

    if not isfinite(args.fps) or args.fps <= 0:
        parser.error("FPS must be finite and positive")

    if not isfinite(args.duration) or args.duration <= args.delay + 2:
        parser.error("Recording duration is too short")

    window = focus_game_window()
    frame = capture_frame(window)

    height, width = frame.shape[:2]

    calibration = InputCalibration(
        scale_x=args.scale[0],
        scale_y=args.scale[1],
        offset_x=args.offset[0],
        offset_y=args.offset[1],
    )

    mapper = CoordinateMapper(
        window=window,
        frame_width=width,
        frame_height=height,
        calibration=calibration,
    )

    mouse = TimedMouseController(mapper)

    anchor = Point(*args.anchor)
    angle = radians(args.angle)

    release = Point(
        anchor.x - args.distance * cos(angle),
        anchor.y + args.distance * sin(angle),
    )

    mapper.device_position(anchor)
    mapper.device_position(release)

    print("========== LAUNCH CONFIGURATION ==========")
    print(f"Resolution: {width}x{height}")
    print(f"Anchor:     {anchor}")
    print(f"Release:    {release}")
    print(f"Distance:   {args.distance:.4f} px")
    print(f"Angle:      {args.angle:.4f} deg")
    print(f"Device anchor:  {mapper.device_position(anchor)}")
    print(f"Device release: {mapper.device_position(release)}")

    mouse.move(anchor)
    sleep(0.2)

    cursor = mapper.desktop_to_image(mouse.cursor_position())

    cursor_error = hypot(
        cursor.x - anchor.x,
        cursor.y - anchor.y,
    )

    print(f"Actual cursor: {cursor}")
    print(f"Cursor error:  {cursor_error:.4f} px")

    if cursor_error > 5:
        raise RuntimeError("Mouse calibration error exceeds 5 px")

    if not args.execute:
        print("PREVIEW ONLY: No bird launched")
        return

    print("\nRECORDING CONTROLLED LAUNCH", flush=True)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            execute_launch,
            mouse,
            anchor,
            release,
            args.delay,
        )

        recording = record_flight(
            lambda: capture_frame(window),
            args.duration,
            args.fps,
        )

        event = future.result()

    if not recording.frames:
        raise RuntimeError("No frames captured")

    reference_ns = recording.frames[0].timestamp_ns

    release_time = (event.timestamp_ns - reference_ns) / 1e9

    if not 0 <= release_time < recording.duration:
        raise RuntimeError("Release is outside recording interval")

    args.output.mkdir(parents=True)

    metadata = {
        "schema_version": 1,
        "width": width,
        "height": height,
        "duration": recording.duration,
        "fps": recording.fps,
        "frames": [],
        "launch": {
            "anchor": {
                "x": anchor.x,
                "y": anchor.y,
            },
            "release": {
                "x": release.x,
                "y": release.y,
            },
            "pullback": {
                "x": anchor.x - release.x,
                "y": release.y - anchor.y,
            },
            "distance": args.distance,
            "angle": args.angle,
            "release_time": release_time,
            "release_timestamp_ns": event.timestamp_ns,
            "release_started_ns": event.started_ns,
            "release_completed_ns": event.completed_ns,
            "release_duration_ms": event.duration_ms,
            "release_uncertainty_ms": event.uncertainty_ms,
        },
    }

    for frame, timestamp in zip(
        recording.frames,
        recording.timestamps(),
        strict=True,
    ):
        filename = f"{frame.index:06d}.png"

        if not cv2.imwrite(
            str(args.output / filename),
            frame.image,
        ):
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

    print("\n========== CONTROLLED LAUNCH ==========")
    print(f"Frames: {len(recording.frames)}")
    print(f"FPS: {recording.fps:.3f}")
    print(f"Duration: {recording.duration:.4f}s")
    print(f"Release time: {release_time:.6f}s")
    print(f"Release latency: {event.duration_ms:.4f}ms")
    print(f"Release uncertainty: {event.uncertainty_ms:.4f}ms")
    print(
        f"Median capture: "
        f"{median(f.capture_duration_ms for f in recording.frames):.4f}ms"
    )
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
