import argparse
import json
from math import fsum, hypot, sqrt
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "directory",
        type=Path,
    )

    args = parser.parse_args()

    manual = json.loads((args.directory / "annotations.json").read_text())

    automatic = json.loads((args.directory / "annotations.auto.json").read_text())

    metadata = json.loads((args.directory / "metadata.json").read_text())

    if manual.get("source") == "automatic":
        parser.error("Independent manual annotations required")

    release_time = metadata["launch"]["release_time"]

    truth = {
        item["index"]: item
        for item in manual["observations"]
        if item["time"] > release_time
    }

    predictions = {item["index"]: item for item in automatic["observations"]}

    matched = sorted(truth.keys() & predictions.keys())

    if not matched:
        parser.error("No overlapping annotations")

    errors = [
        hypot(
            truth[index]["x"] - predictions[index]["x"],
            truth[index]["y"] - predictions[index]["y"],
        )
        for index in matched
    ]

    rmse = sqrt(fsum(error**2 for error in errors) / len(errors))

    print("========== TRACKING ACCURACY ==========")
    print(f"Manual annotations: {len(truth)}")
    print(f"Auto annotations:   {len(predictions)}")
    print(f"Matched frames:     {len(matched)}")
    print(f"Recall:             {len(matched) / len(truth):.2%}")
    print(f"RMSE:               {rmse:.6f}px")
    print(f"Median error:       {median(errors):.6f}px")
    print(f"Maximum error:      {max(errors):.6f}px")
    print(
        f"Within 3px:         {sum(error <= 3 for error in errors) / len(errors):.2%}"
    )
    print(
        f"Within 5px:         {sum(error <= 5 for error in errors) / len(errors):.2%}"
    )


if __name__ == "__main__":
    main()
