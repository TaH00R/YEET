import argparse
import subprocess
import sys
from pathlib import Path
from time import sleep

from yeet.capture.window import focus_game_window


def run(script, *args):
    subprocess.run(
        [
            sys.executable,
            script,
            *map(str, args),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser()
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
        "--reset-delay",
        type=float,
        default=4,
    )
    parser.add_argument(
        "--execute",
        action="store_true",
    )
    args = parser.parse_args()

    root = Path("data/launches")

    experiments = [
        (distance, angle)
        for distance in (40, 45, 50, 55)
        for angle in (30, 45, 60)
    ]

    completed = []
    failed = []

    for index, (distance, angle) in enumerate(
        experiments,
        start=16,
    ):
        name = f"launch_{index:03d}"
        directory = root / name

        print(
            f"\n========== {name} ==========",
            flush=True,
        )
        print(f"Distance: {distance}px")
        print(f"Angle: {angle}°")

        if not args.execute:
            continue

        try:
            if not (directory / "metadata.json").exists():
                if directory.exists():
                    raise ValueError("Incomplete recording")

                focus_game_window()

                subprocess.run(
                    ["ydotool", "key", "19:1", "19:0"],
                    check=True,
                )

                sleep(args.reset_delay)

                run(
                    "scripts/record_launch.py",
                    "--output",
                    directory,
                    "--anchor",
                    *args.anchor,
                    "--scale",
                    *args.scale,
                    "--offset",
                    *args.offset,
                    "--distance",
                    distance,
                    "--angle",
                    angle,
                    "--execute",
                )

            if not (directory / "annotations.json").exists():
                run(
                    "scripts/auto_annotate.py",
                    "--root",
                    root,
                    "--shots",
                    name,
                    "--apply",
                )

            run(
                "benchmarks/launch_measurement.py",
                directory,
            )

            completed.append(name)

        except (
            ValueError,
            OSError,
            subprocess.CalledProcessError,
        ) as error:
            failed.append(name)
            print(f"FAILED: {error}")
            break

    if not args.execute:
        return

    run("benchmarks/launch_dataset.py")

    print("\n========== EXPANSION SUMMARY ==========")
    print(f"Completed: {len(completed)}/{len(experiments)}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()