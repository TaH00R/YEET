import argparse
from pathlib import Path
from time import sleep

import cv2

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "name",
        choices=(
            "playing",
            "paused",
            "transition",
            "victory",
            "defeat",
        ),
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/references/states"),
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    if args.delay < 0:
        parser.error("Delay must be nonnegative")

    window = focus_game_window()

    sleep(args.delay)

    frame = capture_frame(window)

    args.directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = args.directory / f"{args.name}.png"

    if not cv2.imwrite(str(output), frame):
        raise RuntimeError(f"Cannot save {output}")

    height, width = frame.shape[:2]

    print("========== STATE CAPTURE ==========")
    print(f"State: {args.name}")
    print(f"Resolution: {width}x{height}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
