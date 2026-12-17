import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.control.camera import CameraController
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
)
from yeet.control.game import GameController
from yeet.control.session import GameSession
from yeet.control.timed_mouse import TimedMouseController
from yeet.vision.adaptive_terrain import (
    DEFAULT_ADAPTIVE_CONFIG,
    AdaptiveTerrainSegmenter,
)
from yeet.vision.stability import SceneStabilizer
from yeet.vision.state import GameStateDetector


def capture_prepared_scene(args):
    print("========== SCENE PREPARATION ==========")
    print("Focusing Angry Birds...", flush=True)

    window = focus_game_window()

    frame = capture_frame(window)
    height, width = frame.shape[:2]

    mapper = CoordinateMapper(
        window=window,
        frame_width=width,
        frame_height=height,
        calibration=InputCalibration(
            scale_x=args.scale[0],
            scale_y=args.scale[1],
            offset_x=args.offset[0],
            offset_y=args.offset[1],
        ),
    )

    mouse = TimedMouseController(mapper)

    detector = GameStateDetector(
        directory=args.templates,
    )

    game = GameController(mouse, detector)
    camera = CameraController(mouse)
    stabilizer = SceneStabilizer()

    session = GameSession(
        game=game,
        camera=camera,
        stabilizer=stabilizer,
    )

    print(
        "Resuming, zooming out and stabilizing...",
        flush=True,
    )

    prepared = session.prepare_scene(
        timeout=args.prepare_timeout,
    )

    frame = prepared.frame

    height, width = frame.shape[:2]

    print(f"Resolution: {width}x{height}")

    print(f"Preparation: {prepared.elapsed_seconds:.3f}s")

    print(f"Stable frames: {prepared.consecutive_stable}")

    return frame


def load_image(path):
    print(f"Loading image: {path}")

    image = cv2.imread(str(path))

    if image is None:
        raise SystemExit(f"Could not read image: {path}")

    return image


def create_overlay(image, terrain):
    overlay = image.copy()

    selected = terrain.mask != 0

    overlay[selected] = (
        overlay[selected].astype(np.float32) * 0.55
        + np.array(
            [0, 255, 0],
            dtype=np.float32,
        )
        * 0.45
    ).astype(np.uint8)

    for region in terrain.regions:
        if not region.contour:
            continue

        contour = np.array(
            [
                [
                    round(point.x),
                    round(point.y),
                ]
                for point in region.contour
            ],
            dtype=np.int32,
        )

        cv2.polylines(
            overlay,
            [contour],
            True,
            (255, 255, 0),
            2,
        )

    previous = None

    for x, y in enumerate(terrain.ground_profile):
        if y is None:
            previous = None
            continue

        current = (x, y)

        if previous is not None:
            cv2.line(
                overlay,
                previous,
                current,
                (0, 0, 255),
                2,
            )

        previous = current

    return overlay


def create_profile_image(image, terrain):
    profile = image.copy()

    previous = None

    for x, y in enumerate(terrain.ground_profile):
        if y is None:
            previous = None
            continue

        current = (x, y)

        if previous is not None:
            cv2.line(
                profile,
                previous,
                current,
                (0, 0, 255),
                2,
            )

        previous = current

    return profile


def create_palette_image(palette):
    count = len(palette.centers)

    width = 640
    row_height = 80

    height = max(
        row_height,
        count * row_height,
    )

    output = np.full(
        (height, width, 3),
        24,
        dtype=np.uint8,
    )

    for index, (center, tolerance) in enumerate(
        zip(
            palette.centers,
            palette.distances,
            strict=True,
        )
    ):
        lab = np.array(
            [[center]],
            dtype=np.float32,
        )

        lab = np.clip(
            np.rint(lab),
            0,
            255,
        ).astype(np.uint8)

        bgr = cv2.cvtColor(
            lab,
            cv2.COLOR_LAB2BGR,
        )[0, 0]

        color = tuple(int(value) for value in bgr)

        top = index * row_height

        cv2.rectangle(
            output,
            (12, top + 12),
            (122, top + row_height - 12),
            color,
            -1,
        )

        cv2.putText(
            output,
            f"Cluster {index + 1}",
            (140, top + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        values = ", ".join(f"{value:.1f}" for value in center)

        cv2.putText(
            output,
            f"LAB: ({values})",
            (140, top + 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            output,
            f"Tolerance: {tolerance:.2f}",
            (140, top + 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )

    return output


def create_comparison(image, overlay, mask):
    height, width = image.shape[:2]

    preview_width = min(
        960,
        width,
    )

    preview_height = round(height * preview_width / width)

    size = (
        preview_width,
        preview_height,
    )

    original_preview = cv2.resize(
        image,
        size,
        interpolation=cv2.INTER_AREA,
    )

    overlay_preview = cv2.resize(
        overlay,
        size,
        interpolation=cv2.INTER_AREA,
    )

    mask_preview = cv2.resize(
        mask,
        size,
        interpolation=cv2.INTER_NEAREST,
    )

    mask_preview = cv2.cvtColor(
        mask_preview,
        cv2.COLOR_GRAY2BGR,
    )

    panels = []

    for title, panel in (
        ("ORIGINAL", original_preview),
        ("ADAPTIVE TERRAIN", overlay_preview),
        ("OCCUPANCY MASK", mask_preview),
    ):
        header = np.full(
            (36, preview_width, 3),
            24,
            dtype=np.uint8,
        )

        cv2.putText(
            header,
            title,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        panels.append(np.vstack((header, panel)))

    return np.vstack(panels)


def save_outputs(image, result, output):
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    terrain = result.terrain

    mask = terrain.mask * 255

    ground = terrain.ground_mask * 255

    overlay = create_overlay(
        image,
        terrain,
    )

    profile = create_profile_image(
        image,
        terrain,
    )

    palette = create_palette_image(result.diagnostics.palette)

    comparison = create_comparison(
        image,
        overlay,
        mask,
    )

    outputs = (
        ("original.png", image),
        ("mask.png", mask),
        ("ground.png", ground),
        ("overlay.png", overlay),
        ("profile.png", profile),
        ("palette.png", palette),
        ("comparison.png", comparison),
    )

    for filename, data in outputs:
        path = output / filename

        if not cv2.imwrite(
            str(path),
            data,
        ):
            raise SystemExit(f"Could not write {path}")

        print(f"Saved: {path}")


def report(result, elapsed):
    terrain = result.terrain

    profile = [value for value in terrain.ground_profile if value is not None]

    print()
    print("========== TERRAIN RECONSTRUCTION ==========")

    print(f"Resolution: {terrain.width}x{terrain.height}")

    print(f"Reconstruction time: {elapsed * 1000:.3f} ms")

    print(f"Candidate pixels: {result.candidate_pixels:,}")

    print(f"Cleaned pixels: {result.cleaned_pixels:,}")

    print(f"Occupied pixels: {terrain.occupied_pixels:,}")

    print(f"Terrain coverage: {terrain.coverage:.2%}")

    print(f"Accepted regions: {result.accepted_components}")

    print(f"Rejected regions: {result.rejected_components}")

    print(f"Ground profile coverage: {len(profile) / terrain.width:.2%}")

    if profile:
        print(f"Minimum ground Y: {min(profile)}")

        print(f"Maximum ground Y: {max(profile)}")

        print(f"Median ground Y: {np.median(profile):.2f}")

        print(f"Terrain elevation range: {max(profile) - min(profile)} px")

    print()
    print("========== TERRAIN REGIONS ==========")

    if not terrain.regions:
        print("No terrain regions detected")

    for region in terrain.regions:
        category = "ground" if region.ground_connected else "platform"

        print(
            f"Region {region.id:3d} | "
            f"Type: {category:8s} | "
            f"Area: {region.area:8,d} px | "
            f"Contour vertices: "
            f"{len(region.contour):4d}"
        )

    diagnostics = result.diagnostics

    print()
    print("========== ADAPTIVE DIAGNOSTICS ==========")

    print(f"Ground samples: {diagnostics.palette.sample_count:,}")

    print(f"Learned colors: {len(diagnostics.palette.centers)}")

    for index, (center, tolerance) in enumerate(
        zip(
            diagnostics.palette.centers,
            diagnostics.palette.distances,
            strict=True,
        ),
        start=1,
    ):
        print(
            f"  Cluster {index}: "
            f"LAB={tuple(round(v, 2) for v in center)} "
            f"| Tolerance={tolerance:.2f}"
        )

    print(f"GrabCut refinement: {diagnostics.refinement_applied}")

    print(f"Reliable reconstruction: {diagnostics.reliable}")

    print(f"Profile coverage: {diagnostics.profile_coverage:.2%}")

    for warning in diagnostics.warnings:
        print(f"WARNING: {warning}")

    print()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Automatically capture and reconstruct "
            "Angry Birds terrain using adaptive segmentation"
        )
    )

    parser.add_argument(
        "image",
        type=Path,
        nargs="?",
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/terrain"),
    )

    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("data/templates"),
    )

    parser.add_argument(
        "--scale",
        nargs=2,
        type=float,
        default=(2.0, 2.0),
    )

    parser.add_argument(
        "--offset",
        nargs=2,
        type=float,
        default=(0.0, 0.0),
    )

    parser.add_argument(
        "--prepare-timeout",
        type=float,
        default=15.0,
    )

    parser.add_argument(
        "--processing-width",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--clusters",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--min-distance",
        type=float,
        default=12.0,
    )

    parser.add_argument(
        "--max-distance",
        type=float,
        default=45.0,
    )

    parser.add_argument(
        "--opening",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--closing",
        type=int,
        default=7,
    )

    parser.add_argument(
        "--strict",
        action="store_true",
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    config = replace(
        DEFAULT_ADAPTIVE_CONFIG,
        processing_width=args.processing_width,
        grabcut_iterations=args.iterations,
        clusters=args.clusters,
        minimum_color_distance=args.min_distance,
        maximum_color_distance=args.max_distance,
        opening_size=args.opening,
        closing_size=args.closing,
    )

    if args.image is None:
        image = capture_prepared_scene(args)
    else:
        image = load_image(args.image)

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    print()
    print("========== ADAPTIVE SEGMENTATION ==========")

    print(f"Processing width: {config.processing_width}")

    print(f"Color clusters: {config.clusters}")

    print(f"GrabCut iterations: {config.grabcut_iterations}")

    print(
        "Learning terrain appearance...",
        flush=True,
    )

    segmenter = AdaptiveTerrainSegmenter(config)

    start = perf_counter()

    result = segmenter.reconstruct(rgb)

    elapsed = perf_counter() - start

    report(
        result,
        elapsed,
    )

    print("========== SAVING OUTPUTS ==========")

    save_outputs(
        image,
        result,
        args.output,
    )

    print()
    print(f"Output directory: {args.output}")

    if not result.diagnostics.reliable:
        print("Terrain reconstruction completed with reliability warnings.")

        if args.strict:
            raise SystemExit(1)
    else:
        print("Terrain reconstruction complete.")


if __name__ == "__main__":
    main()
