import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from yeet.control.mastery import summarize_campaign


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--histories",
        type=Path,
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    for path in args.histories:
        history = json.loads(path.read_text(encoding="utf-8"))

        metrics = summarize_campaign(history)

        print(f"\n========== {path.parent.name} ==========")
        print(json.dumps(metrics, indent=2))

        for level in history.get("levels", []):
            print(f"\nLEVEL {level['index']}")

            results = []

            for attempt in level["attempts"]:
                result = attempt.get("result")

                if not result or not result.get("complete"):
                    continue

                shots = sum(shot.get("executed") is True for shot in attempt["shots"])

                stars = result.get("stars")
                score = result.get("score")

                print(
                    f"Attempt {attempt['index']} | "
                    f"Stars: {stars} | "
                    f"Score: {score} | "
                    f"Shots: {shots}"
                )

                if type(score) is int:
                    results.append(score)

            if results:
                print(f"First score: {results[0]}")
                print(f"Best score: {max(results)}")

                if results[0] > 0:
                    improvement = (max(results) - results[0]) / results[0] * 100

                    print(f"Best improvement: {improvement:.2f}%")

        samples = []

        for _ in range(args.iterations):
            start = perf_counter()

            summarize_campaign(history)

            samples.append((perf_counter() - start) * 1e6)

        print(f"\nMetrics aggregation median: {median(samples):.3f} us")


if __name__ == "__main__":
    main()
