import argparse
import json
import subprocess
import sys
from itertools import pairwise
from math import fsum, hypot, sqrt
from pathlib import Path
from statistics import median
from time import sleep

from yeet.capture.window import focus_game_window

TARGETS = (
    (900, 650),
    (1000, 600),
    (1100, 550),
    (1200, 650),
    (1300, 500),
)


def run_script(script, *arguments):
    subprocess.run(
        [
            sys.executable,
            script,
            *map(str, arguments),
        ],
        check=True,
    )


def reset_level(delay):
    focus_game_window()

    subprocess.run(
        ["ydotool", "key", "19:1", "19:0"],
        check=True,
    )

    sleep(delay)


def evaluate(directory):
    plan = json.loads((directory / "plan.json").read_text())

    annotations = json.loads((directory / "annotations.json").read_text())

    metadata = json.loads((directory / "metadata.json").read_text())

    target = plan["target"]
    release_time = metadata["launch"]["release_time"]

    points = sorted(
        (item for item in annotations["observations"] if item["time"] > release_time),
        key=lambda item: item["time"],
    )

    if not points:
        raise ValueError("No airborne observations")

    closest = min(
        hypot(
            item["x"] - target["x"],
            item["y"] - target["y"],
        )
        for item in points
    )

    crossings = []

    for first, second in pairwise(points):
        if second["time"] - first["time"] > 0.15:
            continue

        dx = second["x"] - first["x"]

        if dx <= 0:
            continue

        fraction = (target["x"] - first["x"]) / dx

        if 0 <= fraction <= 1:
            y = first["y"] + fraction * (second["y"] - first["y"])

            crossings.append(y - target["y"])

    signed_error = min(crossings, key=abs) if crossings else None

    return {
        "id": directory.name,
        "target": target,
        "distance": plan["distance"],
        "angle": plan["angle"],
        "predicted_miss": plan["predicted_miss"],
        "planning_time_ms": plan["planning_time_ms"],
        "observations": len(points),
        "closest_sample": closest,
        "crossed_target": signed_error is not None,
        "signed_error": signed_error,
        "actual_miss": (abs(signed_error) if signed_error is not None else None),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/targeting_benchmark"),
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
        "--repetitions",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--reset-delay",
        type=float,
        default=4,
    )
    parser.add_argument(
        "--hit-radius",
        type=float,
        default=25,
    )
    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("Repetitions must be positive")

    if args.reset_delay < 0:
        parser.error("Reset delay must be nonnegative")

    if args.hit_radius <= 0:
        parser.error("Hit radius must be positive")

    results = []
    failures = []

    for index, target in enumerate(TARGETS, 1):
        for repeat in range(1, args.repetitions + 1):
            name = f"target_{index:03d}_run_{repeat:02d}"
            directory = args.root / name

            print(
                f"\n========== {name} ==========",
                flush=True,
            )

            print(f"Target: {target}")

            if not args.execute:
                print("PREVIEW: Pending experiment")
                continue

            try:
                if not directory.exists():
                    reset_level(args.reset_delay)

                    run_script(
                        "scripts/shoot_at.py",
                        "--anchor",
                        *args.anchor,
                        "--target",
                        *target,
                        "--scale",
                        *args.scale,
                        "--offset",
                        *args.offset,
                        "--output",
                        directory,
                        "--preview",
                        args.root / f"{name}.png",
                        "--execute",
                    )

                if not (directory / "plan.json").exists():
                    raise ValueError("Shot rejected or recording incomplete")

                if not (directory / "annotations.json").exists():
                    run_script(
                        "scripts/auto_annotate.py",
                        "--root",
                        args.root,
                        "--shots",
                        name,
                        "--apply",
                    )

                run_script(
                    "benchmarks/launch_measurement.py",
                    directory,
                )

                result = evaluate(directory)

                results.append(result)

                print(f"Actual miss: {result['actual_miss']}")

            except (
                OSError,
                ValueError,
                KeyError,
                subprocess.CalledProcessError,
            ) as error:
                failures.append(
                    {
                        "id": name,
                        "error": str(error),
                    }
                )

                print(f"FAILED: {error}")

    if not args.execute:
        return

    attempted = len(TARGETS) * args.repetitions

    valid = [item for item in results if item["crossed_target"]]

    errors = [item["actual_miss"] for item in valid]

    hits = sum(error <= args.hit_radius for error in errors)

    print("\n========== TARGETING SUMMARY ==========")

    print(f"Attempted: {attempted}")
    print(f"Evaluated: {len(results)}")
    print(f"Target crossings: {len(valid)}")
    print(f"Failures: {len(failures)}")

    print(f"Within {args.hit_radius}px: {hits}/{attempted} ({hits / attempted:.2%})")

    if errors:
        print(f"Median miss: {median(errors):.6f}px")
        print(f"Maximum miss: {max(errors):.6f}px")

        print(f"Targeting RMSE: {sqrt(fsum(e**2 for e in errors) / len(errors)):.6f}px")

    if results:
        print(
            f"Median planning time: "
            f"{median(item['planning_time_ms'] for item in results):.6f}ms"
        )

    args.root.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = args.root / "results.json"

    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "attempted": attempted,
                "evaluated": len(results),
                "crossings": len(valid),
                "hits": hits,
                "hit_rate": hits / attempted,
                "hit_radius": args.hit_radius,
                "results": results,
                "failures": failures,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
