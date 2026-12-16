import argparse
import json
from pathlib import Path
from time import monotonic, sleep

import cv2

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.vision.score_segmentation import (
    extract_final_score_region,
    score_mask,
    segment_digits,
)
from yeet.vision.state import GameState, GameStateDetector


def save_image(path, image):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Cannot save {path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--wait",
        type=float,
        default=120,
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=8,
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=15,
    )

    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists")

    if min(args.wait, args.duration, args.fps) <= 0:
        parser.error("Timing parameters must be positive")

    window = focus_game_window()
    detector = GameStateDetector()

    print(
        "Waiting for victory screen...",
        flush=True,
    )

    deadline = monotonic() + args.wait

    while monotonic() < deadline:
        frame = capture_frame(window)

        state = detector.detect(frame).state

        if state is GameState.VICTORY:
            break

        sleep(0.05)

    else:
        raise TimeoutError("Victory screen not detected")

    print("Victory detected", flush=True)

    args.output.mkdir(parents=True)

    start = monotonic()
    interval = 1 / args.fps

    records = []
    seen = set()
    sample_count = 0

    while monotonic() - start < args.duration:
        iteration_start = monotonic()

        frame = capture_frame(window)

        state = detector.detect(frame).state

        if state is not GameState.VICTORY:
            break

        region = extract_final_score_region(frame)
        mask = score_mask(region)
        glyphs = segment_digits(mask)

        if glyphs:
            fingerprint = tuple(glyph.image.tobytes() for glyph in glyphs)

            if fingerprint not in seen:
                seen.add(fingerprint)

                name = f"sample_{sample_count:04d}"

                directory = args.output / name

                save_image(
                    directory / "region.png",
                    region,
                )

                save_image(
                    directory / "mask.png",
                    mask,
                )

                paths = []

                for index, glyph in enumerate(glyphs):
                    path = directory / f"digit_{index}.png"

                    save_image(path, glyph.image)

                    paths.append(str(path.relative_to(args.output)))

                elapsed = monotonic() - start

                records.append(
                    {
                        "sample": name,
                        "elapsed_seconds": elapsed,
                        "glyph_count": len(glyphs),
                        "glyphs": paths,
                    }
                )

                sample_count += 1

                print(
                    f"{name} | Time: {elapsed:.3f}s | Glyphs: {len(glyphs)}",
                    flush=True,
                )

        remaining = interval - (monotonic() - iteration_start)

        if remaining > 0:
            sleep(remaining)

    manifest = {
        "schema_version": 1,
        "samples": records,
    }

    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n========== SUMMARY ==========")
    print(f"Unique score samples: {len(records)}")
    print(f"Total glyphs: {sum(r['glyph_count'] for r in records)}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
