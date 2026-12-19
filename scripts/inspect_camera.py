import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import sleep

import cv2

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.control.camera import CameraController
from yeet.control.camera_inspection import CameraInspector
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
    Point,
)
from yeet.control.mouse import MouseController


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--button",
        nargs=2,
        type=float,
        required=True,
    )

    parser.add_argument(
        "--scale",
        nargs=2,
        type=float,
        default=(1.0, 1.0),
    )

    parser.add_argument(
        "--offset",
        nargs=2,
        type=float,
        default=(0.0, 0.0),
    )

    parser.add_argument(
        "--pan",
        nargs=4,
        type=float,
        action="append",
        default=[],
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/debug/native_camera"),
    )

    args = parser.parse_args()

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    window = focus_game_window()

    sleep(0.5)

    frame = capture_frame(window)
    height, width = frame.shape[:2]

    mapper = CoordinateMapper(
        window=window,
        frame_width=width,
        frame_height=height,
        calibration=InputCalibration(
            scale_x=args.scale[0],
            scale_y=args.scale[1],
            offset_x=args.offset[0],
            offset_y=args.offset[1],
        ),
    )

    camera = CameraController(
        MouseController(mapper),
    )

    inspector = CameraInspector(
        camera,
        lambda: capture_frame(window),
    )

    button = (
        Point(*args.button)
        if args.button is not None
        else Point(width * (75 / 1440), height * (783 / 810))
    )

    pans = tuple(
        (
            Point(values[0], values[1]),
            Point(values[2], values[3]),
        )
        for values in args.pan
    )

    print("========== NATIVE CAMERA INSPECTION ==========")
    print(f"Resolution: {width}x{height}")
    print(f"Zoom button: {button}")
    print(f"Requested pans: {len(pans)}")

    result = inspector.inspect(
        button,
        pans,
    )

    cv2.imwrite(
        str(args.output / "overview.png"),
        result.overview,
    )

    observations = []

    for index, observation in enumerate(
        result.observations,
        start=1,
    ):
        name = f"inspection_{index:02d}"

        cv2.imwrite(
            str(args.output / f"{name}.png"),
            observation.frame,
        )

        transform = observation.transform

        print(f"\n========== VIEW {index} ==========")
        print(f"Scale: {transform.scale:.4f}x")

        print(
            "Translation: "
            f"({transform.translation_x:.2f}, "
            f"{transform.translation_y:.2f})",
        )

        print(f"Inliers: {transform.inliers}")
        print(f"Inlier ratio: {transform.inlier_ratio:.2%}")
        print(f"Median error: {transform.median_error:.3f} px")
        print(f"Observation: {observation.elapsed_ms:.2f} ms")

        observations.append(
            {
                "frame": name,
                "transform": asdict(transform),
                "elapsed_ms": observation.elapsed_ms,
            }
        )

    cv2.imwrite(
        str(args.output / "restored.png"),
        result.restored_frame,
    )

    print("\n========== RESULT ==========")
    print(f"Zoom confirmed: {result.zoom_confirmed}")
    print(f"Valid views: {len(result.observations)}")
    print(f"Restored: {result.restored}")
    print(f"Successful: {result.successful}")
    print(f"Total: {result.elapsed_ms:.2f} ms")

    report = {
        "resolution": [width, height],
        "button": list(args.button),
        "observations": observations,
        "restored": result.restored,
        "successful": result.successful,
        "restoration_transform": (
            asdict(result.restoration_transform)
            if result.restoration_transform is not None
            else None
        ),
        "elapsed_ms": result.elapsed_ms,
    }

    (args.output / "report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"Saved: {args.output}")

    if not result.successful:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
