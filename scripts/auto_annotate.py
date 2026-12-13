import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2

from yeet.vision.flight_tracker import (
    TrackingFrame,
    detect_red_birds,
    track_flight,
)
from yeet.world.geometry import Point


def annotate(directory, gravity, args):
    metadata = json.loads((directory / "metadata.json").read_text())

    launch = metadata["launch"]

    release = Point(
        launch["release"]["x"],
        launch["release"]["y"],
    )

    release_time = launch["release_time"]

    frames = []
    reference = None

    start = perf_counter()

    for item in metadata["frames"]:
        if item["time"] <= release_time:
            continue

        image = cv2.imread(str(directory / item["filename"]))

        if image is None:
            continue

        if reference is None:
            reference = image.copy()

        candidates = detect_red_birds(
            image,
            min_area=args.min_area,
            max_area=args.max_area,
        )

        frames.append(
            TrackingFrame(
                index=item["index"],
                time=item["time"],
                candidates=candidates,
            )
        )

    result = track_flight(
        frames,
        release,
        release_time,
        gravity,
        tolerance=args.tolerance,
    )

    if reference is None:
        raise ValueError("No reference image available")

    observations = [
        {
            "index": item.index,
            "time": item.time,
            "x": round(item.position.x, 3),
            "y": round(item.position.y, 3),
        }
        for item in result.observations
    ]

    accepted = (
        result.rmse <= args.max_rmse
        and result.coverage >= 0.5
        and len(observations) >= 5
    )

    data = {
        "schema_version": 1,
        "coordinate_system": "screen",
        "source": "automatic",
        "quality": {
            "accepted": accepted,
            "rmse": result.rmse,
            "duration": result.duration,
            "coverage": result.coverage,
        },
        "observations": observations,
    }

    output = directory / "annotations.auto.json"

    output.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    for item in result.observations:
        position = (
            round(item.position.x),
            round(item.position.y),
        )

        cv2.circle(
            reference,
            position,
            4,
            (0, 255, 0),
            -1,
        )

    cv2.imwrite(
        str(directory / "tracking_overlay.png"),
        reference,
    )

    manual = directory / "annotations.json"

    if args.apply and accepted and not manual.exists():
        manual.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8",
        )

    elapsed = perf_counter() - start

    print(f"Observations: {len(observations)}")
    print(f"Duration:     {result.duration:.4f}s")
    print(f"RMSE:         {result.rmse:.4f}px")
    print(f"Coverage:     {result.coverage * 100:.2f}%")
    print(f"Processing:   {elapsed:.3f}s")
    print(f"Status:       {'ACCEPTED' if accepted else 'REVIEW'}")

    return accepted


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/launches"),
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/calibration/physics.json"),
    )
    parser.add_argument(
        "--shots",
        nargs="+",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=40,
    )
    parser.add_argument(
        "--max-area",
        type=int,
        default=5000,
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=12,
    )
    parser.add_argument(
        "--max-rmse",
        type=float,
        default=5,
    )
    parser.add_argument(
        "--apply",
        action="store_true",
    )

    args = parser.parse_args()

    calibration = json.loads(args.calibration.read_text())

    gravity = calibration["gravity"]

    paths = sorted(args.root.glob("*/metadata.json"))

    if args.shots:
        paths = [path for path in paths if path.parent.name in args.shots]

    if not paths:
        parser.error("No recordings found")

    accepted = []
    rejected = []
    failed = []

    for path in paths:
        directory = path.parent

        print(
            f"\n========== {directory.name} ==========",
            flush=True,
        )

        try:
            success = annotate(
                directory,
                gravity,
                args,
            )

            if success:
                accepted.append(directory.name)
            else:
                rejected.append(directory.name)

        except (
            ValueError,
            KeyError,
            OSError,
        ) as error:
            print(f"FAILED: {error}")
            failed.append(directory.name)

    print("\n========== TRACKING SUMMARY ==========")

    print(
        json.dumps(
            {
                "accepted": accepted,
                "rejected": rejected,
                "failed": failed,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
