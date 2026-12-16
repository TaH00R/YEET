import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from time import sleep

import cv2
import numpy as np

from yeet.capture.flight import FlightRecording, record_flight
from yeet.control.coordinates import Point
from yeet.control.timed_mouse import TimedMouseController


def execute_launch(
    mouse: TimedMouseController,
    anchor: Point,
    release: Point,
    delay: float,
):
    sleep(delay)

    mouse.last_release = None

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


def launch_metadata(
    recording: FlightRecording,
    anchor: Point,
    release: Point,
    event,
) -> dict:
    if len(recording.frames) < 2:
        raise ValueError("Insufficient recorded frames")

    reference = recording.frames[0].timestamp_ns

    release_time = (event.timestamp_ns - reference) / 1e9

    if not 0 <= release_time < recording.duration:
        raise ValueError("Release outside recording interval")

    height, width = recording.frames[0].image.shape[:2]

    dx = anchor.x - release.x
    dy = release.y - anchor.y

    return {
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
                "x": dx,
                "y": dy,
            },
            "distance": hypot(dx, dy),
            "angle": degrees(atan2(dy, dx)),
            "release_time": release_time,
            "release_timestamp_ns": event.timestamp_ns,
            "release_started_ns": event.started_ns,
            "release_completed_ns": event.completed_ns,
            "release_duration_ms": event.duration_ms,
            "release_uncertainty_ms": event.uncertainty_ms,
        },
    }


def save_recording(
    recording: FlightRecording,
    metadata: dict,
    output: Path,
) -> None:
    output.mkdir(parents=True, exist_ok=False)

    metadata = {
        **metadata,
        "frames": [],
    }

    for frame, timestamp in zip(
        recording.frames,
        recording.timestamps(),
        strict=True,
    ):
        filename = f"{frame.index:06d}.png"

        saved = cv2.imwrite(
            str(output / filename),
            frame.image,
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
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

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def record_controlled_launch(
    mouse: TimedMouseController,
    capture: Callable[[], np.ndarray],
    anchor: Point,
    release: Point,
    output: Path,
    *,
    duration: float = 5.0,
    fps: float = 30.0,
    delay: float = 0.5,
) -> dict:
    if not isfinite(delay) or delay < 0:
        raise ValueError("Invalid launch delay")

    if not isfinite(duration) or duration <= delay + 2:
        raise ValueError("Recording duration is too short")

    if not isfinite(fps) or fps <= 0:
        raise ValueError("Invalid recording FPS")

    if output.exists():
        raise FileExistsError(output)

    mouse.mapper.device_position(anchor)
    mouse.mapper.device_position(release)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            execute_launch,
            mouse,
            anchor,
            release,
            delay,
        )

        recording = record_flight(
            capture,
            duration,
            fps,
        )

        event = future.result()

    metadata = launch_metadata(
        recording,
        anchor,
        release,
        event,
    )

    save_recording(
        recording,
        metadata,
        output,
    )

    return {
        "frames": len(recording.frames),
        "fps": recording.fps,
        "duration": recording.duration,
        "memory_bytes": recording.memory_bytes,
        "release_time": metadata["launch"]["release_time"],
        "release_timestamp_ns": event.timestamp_ns,
        "release_latency_ms": event.duration_ms,
        "release_uncertainty_ms": event.uncertainty_ms,
        "median_capture_ms": float(
            np.median([frame.capture_duration_ms for frame in recording.frames])
        ),
        "output": str(output),
    }
