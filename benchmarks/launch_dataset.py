import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/launches"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/calibration/launch_dataset.json"),
    )

    parser.add_argument(
        "--max-rmse",
        type=float,
        default=5,
    )

    args = parser.parse_args()

    samples = []
    rejected = []

    for path in sorted(args.root.glob("*/measurement.json")):
        measurement = json.loads(path.read_text(encoding="utf-8"))

        measurement["id"] = path.parent.name

        if measurement["rmse"] > args.max_rmse:
            rejected.append(measurement)
            continue

        samples.append(measurement)

    if not samples:
        parser.error("No valid launch measurements found")

    print("========== LAUNCH DATASET ==========")
    print(f"Accepted: {len(samples)}")
    print(f"Rejected: {len(rejected)}")

    print("\n========== INDIVIDUAL SAMPLES ==========")

    for item in samples:
        print(
            f"{item['id']} | "
            f"Distance: {item['commanded_distance']:6.2f} | "
            f"Angle: {item['commanded_angle']:6.2f} | "
            f"Speed: {item['launch_speed']:8.3f} | "
            f"Gain: {item['speed_gain']:7.4f} | "
            f"Angle error: {item['angle_error']:+7.3f} | "
            f"RMSE: {item['rmse']:.4f}"
        )

    groups = defaultdict(list)

    for item in samples:
        distance = round(
            item["commanded_distance"],
            3,
        )

        groups[distance].append(item)

    print("\n========== POWER RESPONSE ==========")

    for distance, group in sorted(groups.items()):
        speed = mean(item["launch_speed"] for item in group)

        gain = mean(item["speed_gain"] for item in group)

        print(
            f"Distance: {distance:6.2f} | "
            f"Samples: {len(group):2d} | "
            f"Mean speed: {speed:8.3f} | "
            f"Mean gain: {gain:.6f}"
        )

    print("\n========== DATA QUALITY ==========")

    print(f"Median RMSE: {median(item['rmse'] for item in samples):.6f} px")

    print(
        f"Median absolute angle error: "
        f"{median(abs(item['angle_error']) for item in samples):.6f}"
    )

    print(
        f"Median release position error: "
        f"{median(item['release_position_error'] for item in samples):.6f} px"
    )

    print(
        f"Median observation delay: "
        f"{median(item['observation_delay'] for item in samples) * 1000:.3f} ms"
    )

    if rejected:
        print("\n========== REJECTED SAMPLES ==========")

        for item in rejected:
            print(f"{item['id']} | RMSE: {item['rmse']:.6f}")

    dataset = {
        "schema_version": 1,
        "accepted": len(samples),
        "rejected": len(rejected),
        "maximum_allowed_rmse": args.max_rmse,
        "samples": samples,
        "rejected_samples": rejected,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            dataset,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
