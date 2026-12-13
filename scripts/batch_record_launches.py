import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import sleep

EXPERIMENTS = (
    (1, 60, 45),
    (2, 30, 15),
    (3, 60, 15),
    (4, 90, 15),
    (5, 30, 30),
    (6, 60, 30),
    (7, 90, 30),
    (8, 30, 45),
    (9, 90, 45),
    (10, 30, 60),
    (11, 60, 60),
    (12, 90, 60),
    (13, 30, 75),
    (14, 60, 75),
    (15, 90, 75),
)


def run_command(command):
    return subprocess.run(command, check=False).returncode == 0


def reset_level(args):
    if not run_command(["ydotool", "key", "19:1", "19:0"]):
        raise RuntimeError("Failed to reset level")

    sleep(args.reset_delay)


def record_launch(args, directory, distance, angle):
    return run_command(
        [
            sys.executable,
            "scripts/record_launch.py",
            "--output",
            str(directory),
            "--anchor",
            *map(str, args.anchor),
            "--scale",
            *map(str, args.scale),
            "--offset",
            *map(str, args.offset),
            "--distance",
            str(distance),
            "--angle",
            str(angle),
            "--duration",
            str(args.duration),
            "--fps",
            str(args.fps),
            "--execute",
        ]
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/launches"),
    )
    parser.add_argument(
        "--anchor",
        nargs=2,
        type=float,
        default=[511, 746],
    )
    parser.add_argument(
        "--scale",
        nargs=2,
        type=float,
        default=[2, 2],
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
        "--reset-delay",
        type=float,
        default=4,
    )
    parser.add_argument(
        "--start",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--end",
        type=int,
        default=15,
    )
    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    if not 1 <= args.start <= args.end <= 15:
        parser.error("Invalid launch range")

    selected = [item for item in EXPERIMENTS if args.start <= item[0] <= args.end]

    completed = []
    skipped = []
    failed = []

    print("========== YEET BATCH RECORDER ==========")

    for index, distance, angle in selected:
        directory = args.root / f"launch_{index:03d}"

        print(f"Launch {index:03d} | Distance: {distance}px | Angle: {angle}°")

        if (directory / "metadata.json").exists():
            print("SKIPPED: Already recorded")
            skipped.append(directory.name)
            continue

        if directory.exists():
            print("FAILED: Incomplete recording exists")
            failed.append(directory.name)
            continue

        if not args.execute:
            print("PREVIEW: Pending recording")
            continue

        try:
            reset_level(args)

            success = record_launch(
                args,
                directory,
                distance,
                angle,
            )

            if not success:
                failed.append(directory.name)
                print("FAILED: Recording unsuccessful")
                break

            completed.append(directory.name)
            print("COMPLETED")

        except (RuntimeError, OSError) as error:
            failed.append(directory.name)
            print(f"FAILED: {error}")
            break

    summary = {
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
    }

    print("\n========== BATCH SUMMARY ==========")
    print(json.dumps(summary, indent=2))

    if args.execute:
        args.root.mkdir(parents=True, exist_ok=True)

        (args.root / "batch_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
