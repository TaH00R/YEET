import argparse
from time import perf_counter_ns

from yeet.physics import Projectile, Trajectory
from yeet.world.geometry import Point


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--speed", type=float, default=30)
    parser.add_argument("--angle", type=float, default=45)
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--height", type=float, default=0)
    parser.add_argument("--samples", type=int, default=101)
    parser.add_argument("--iterations", type=int, default=1000)

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    trajectory = Trajectory(
        Projectile.from_angle(
            Point(0, args.height),
            args.speed,
            args.angle,
            args.gravity,
        )
    )

    samples = trajectory.sample_until_landing(args.samples)

    print("========== TRAJECTORY ANALYSIS ==========")
    print(f"Launch speed:    {args.speed:.4f}")
    print(f"Launch angle:    {args.angle:.4f}")
    print(f"Gravity:         {args.gravity:.4f}")
    print(f"Apex time:       {trajectory.apex_time():.4f}")
    print(f"Maximum height:  {trajectory.maximum_height():.4f}")
    print(f"Flight time:     {samples[-1].time:.4f}")
    print(f"Range:           {trajectory.horizontal_range():.4f}")
    print(f"Impact speed:    {samples[-1].speed:.4f}")
    print(f"Samples:         {len(samples)}")

    print("\n========== PERFORMANCE ==========")

    start = perf_counter_ns()

    for _ in range(args.iterations):
        trajectory.sample_until_landing(args.samples)

    elapsed = perf_counter_ns() - start
    mean_ns = elapsed / args.iterations

    print(f"Iterations:      {args.iterations}")
    print(f"Mean latency:    {mean_ns / 1000:.4f} us")
    print(f"Trajectories/s:  {1e9 / mean_ns:.2f}")
    print(f"Samples/s:       {args.samples * 1e9 / mean_ns:.2f}")

    print("\n========== TRAJECTORY ==========")

    width = 70
    height = 20

    min_x = min(sample.position.x for sample in samples)
    max_x = max(sample.position.x for sample in samples)
    min_y = min(sample.position.y for sample in samples)
    max_y = max(sample.position.y for sample in samples)

    span_x = max(max_x - min_x, 1e-12)
    span_y = max(max_y - min_y, 1e-12)

    grid = [[" " for _ in range(width)] for _ in range(height)]

    for sample in samples:
        x = round((sample.position.x - min_x) / span_x * (width - 1))

        y = round((max_y - sample.position.y) / span_y * (height - 1))

        grid[y][x] = "*"

    for row in grid:
        print("|" + "".join(row) + "|")

    print("+" + "-" * width + "+")


if __name__ == "__main__":
    main()
