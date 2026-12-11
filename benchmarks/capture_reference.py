import argparse
import time
from pathlib import Path

import cv2

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "state",
        choices=["paused", "playing", "level_selection"],
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=10.0,
    )

    args = parser.parse_args()

    output = Path("data/references") / f"{args.state}.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    window = focus_game_window()

    print(
        f"Prepare the {args.state} state.",
        flush=True,
    )

    time.sleep(args.delay)

    frame = capture_frame(window)

    if not cv2.imwrite(str(output), frame):
        raise RuntimeError("Failed to save reference image")

    print(f"Saved: {output}", flush=True)
    print(f"Shape: {frame.shape}", flush=True)
    print("========== CAPTURE COMPLETE ==========", flush=True)


if __name__ == "__main__":
    main()
