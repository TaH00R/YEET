import argparse
import itertools
import json
from pathlib import Path
from statistics import median


def split_segments(observations, max_gap):
    if not observations:
        return []

    segments = [[observations[0]]]

    for observation in observations[1:]:
        previous = segments[-1][-1]
        gap = observation["time"] - previous["time"]

        if gap > max_gap:
            segments.append([observation])
        else:
            segments[-1].append(observation)

    return segments


def clean_annotations(path, min_samples, max_gap, apply):
    data = json.loads(path.read_text())

    observations = sorted(
        data["observations"],
        key=lambda item: item["time"],
    )

    if len(observations) < min_samples:
        print("SKIPPED: Insufficient observations")
        return

    gaps = [
        current["time"] - previous["time"]
        for previous, current in itertools.pairwise(observations)
        if current["time"] > previous["time"]
    ]

    if not gaps:
        print("SKIPPED: Invalid timestamps")
        return

    threshold = max(max_gap, median(gaps) * 5)

    segments = split_segments(
        observations,
        threshold,
    )

    cleaned = max(segments, key=len)

    if len(cleaned) < min_samples:
        print("SKIPPED: No sufficiently long segment")
        return

    removed = len(observations) - len(cleaned)

    print(f"Original observations: {len(observations)}")
    print(f"Detected segments:     {len(segments)}")
    print(f"Gap threshold:         {threshold:.4f}s")
    print(f"Retained observations: {len(cleaned)}")
    print(f"Removed observations:  {removed}")
    print(f"Flight duration:       {cleaned[-1]['time'] - cleaned[0]['time']:.4f}s")

    if removed == 0:
        print("CLEAN: No changes required")
        return

    if not apply:
        print("PREVIEW: No files modified")
        return

    backup = path.with_name("annotations.original.json")

    if not backup.exists():
        backup.write_bytes(path.read_bytes())

    data["observations"] = cleaned

    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    print("CLEANED: Original annotations backed up")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/flights"),
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--max-gap",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--apply",
        action="store_true",
    )

    args = parser.parse_args()

    paths = sorted(args.root.glob("*/annotations.json"))

    if not paths:
        print("No annotation files found")
        return

    for path in paths:
        print(f"\n========== {path.parent.name} ==========")

        try:
            clean_annotations(
                path,
                args.min_samples,
                args.max_gap,
                args.apply,
            )
        except (ValueError, KeyError, OSError) as error:
            print(f"FAILED: {error}")


if __name__ == "__main__":
    main()
