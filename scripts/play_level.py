import argparse
import json
from dataclasses import replace
from math import cos, hypot, isfinite, radians, sin
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np
from plan_level import save_preview
from shoot_at import load_models

from yeet.capture.screen import capture_frame
from yeet.capture.window import (
    find_game_window,
    focus_game_window,
    is_game_focused,
)
from yeet.control.camera import CameraController
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
    Point,
)
from yeet.control.game import GameController
from yeet.control.launch_recording import record_controlled_launch
from yeet.control.session import GameSession
from yeet.control.timed_mouse import TimedMouseController
from yeet.planning.world_planner import (
    WorldPlanner,
    WorldPlannerConfig,
)
from yeet.vision.block_pipeline import BlockPipeline
from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotDetector,
)
from yeet.vision.perception import PerceptionEngine
from yeet.vision.stability import SceneStabilizer
from yeet.vision.state import GameState, GameStateDetector
from yeet.world.state import WorldPhase


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save {path}")


def verify_window(window):
    current = find_game_window()

    if current != window:
        raise RuntimeError("Game window geometry has changed")

    if not is_game_focused(window):
        raise RuntimeError("Game window lost focus")


def verify_cursor(mouse, point, tolerance=5.0):
    mouse.move(point)
    sleep(0.2)

    actual = mouse.mapper.desktop_to_image(mouse.cursor_position())

    error = hypot(
        actual.x - point.x,
        actual.y - point.y,
    )

    print(f"Cursor error: {error:.3f} px")

    if error > tolerance:
        raise RuntimeError("Mouse calibration verification failed")


def verify_scene(reference, current):
    if reference.shape != current.shape:
        raise RuntimeError("Frame dimensions changed")

    first = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2GRAY,
    )

    second = cv2.cvtColor(
        current,
        cv2.COLOR_BGR2GRAY,
    )

    difference = cv2.absdiff(first, second)

    mean = float(difference.mean())

    ratio = np.count_nonzero(difference > 15) / difference.size

    print(f"Scene mean difference: {mean:.4f}")
    print(f"Scene changed ratio: {ratio:.4%}")

    if mean > 1.0 or ratio > 0.01:
        raise RuntimeError("Scene changed after planning")


def estimate_ground(state):
    if state.slingshot is None:
        raise RuntimeError("Slingshot unavailable")

    return float(
        min(
            state.slingshot.bbox.y + state.slingshot.bbox.height,
            state.frame_size.height - 1,
        )
    )


def create_session(args):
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

    return window, mouse, session


def create_perception(args):
    template = cv2.imread(str(args.templates / "slingshot.png"))

    if template is None:
        raise RuntimeError("Slingshot template unavailable")

    locator = AdaptiveSlingshotDetector(template)

    pipeline = BlockPipeline()
    pipeline.warmup()

    return PerceptionEngine(
        slingshot_detector=locator,
        block_pipeline=pipeline,
    )


def analyze(engine, frame, frame_id):
    start = perf_counter()

    state = engine.analyze(
        frame,
        frame_id=frame_id,
        timestamp=perf_counter(),
        phase=WorldPhase.PLAYING,
        standard_rules=True,
    )

    elapsed = (perf_counter() - start) * 1000

    print("\n========== PERCEPTION ==========")
    print(f"Birds: {len(state.birds)}")
    print(f"Pigs: {len(state.pigs)}")
    print(f"Blocks: {len(state.blocks)}")
    print(f"Ready to plan: {state.ready_to_plan}")
    print(f"Perception: {elapsed:.3f} ms")

    if state.slingshot is not None:
        print(f"Anchor: {state.slingshot.anchor}")
        print(f"Scale: {state.slingshot.scale:.4f}")
        print(f"Slingshot score: {state.slingshot.score:.4f}")

    if state.loaded_bird is not None:
        print(f"Loaded bird: {state.loaded_bird.species.value}")

    return state


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gameplay/live_001"),
    )

    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("data/templates"),
    )

    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/calibration"),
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
        "--expected-size",
        nargs=2,
        type=int,
        default=(1840, 1053),
    )

    parser.add_argument(
        "--expected-sling-scale",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--scale-tolerance",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--min-block-score",
        type=float,
        default=0.70,
    )

    parser.add_argument(
        "--prepare-timeout",
        type=float,
        default=15.0,
    )

    parser.add_argument(
        "--settle-timeout",
        type=float,
        default=20.0,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    parser.add_argument(
        "--record-duration",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--record-fps",
        type=float,
        default=30.0,
    )

    parser.add_argument(
        "--anchor-offset",
        nargs=2,
        type=float,
        default=(0.0, 0.0),
    )

    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists")

    if not isfinite(args.expected_sling_scale) or args.expected_sling_scale <= 0:
        parser.error("Invalid expected slingshot scale")

    if not isfinite(args.scale_tolerance) or not 0 <= args.scale_tolerance < 1:
        parser.error("Invalid scale tolerance")

    (
        gravity,
        launch_model,
        position_model,
        position_rmse,
        domain,
    ) = load_models(args.calibration)

    engine = create_perception(args)

    planner = WorldPlanner(
        launch_model=launch_model,
        position_model=position_model,
        gravity=gravity,
        domain=domain,
        config=WorldPlannerConfig(
            min_block_score=args.min_block_score,
        ),
    )

    print("========== INITIALIZATION ==========")
    print(f"Gravity: {gravity:.6f}")
    print(f"Position RMSE: {position_rmse:.3f} px")

    window, mouse, session = create_session(args)

    print("\n========== SCENE PREPARATION ==========")
    print("Focusing, resuming and zooming out...", flush=True)

    prepared = session.prepare_scene(
        timeout=args.prepare_timeout,
    )

    frame = prepared.frame

    height, width = frame.shape[:2]

    print(f"Resolution: {width}x{height}")
    print(f"Preparation stability: {prepared.elapsed_seconds:.3f}s")
    print(f"Stable frames: {prepared.consecutive_stable}")

    if (width, height) != tuple(args.expected_size):
        raise RuntimeError("Live resolution differs from calibrated resolution")

    verify_window(window)

    args.output.mkdir(parents=True)

    save_image(
        args.output / "before.png",
        frame,
    )

    state = analyze(engine, frame, frame_id=1)

    if not state.ready_to_plan:
        raise RuntimeError("World is not ready for planning")

    if state.slingshot is None:
        raise RuntimeError("Slingshot unavailable")

    if state.loaded_bird is None:
        raise RuntimeError("Loaded bird unavailable")

    scale_error = abs(state.slingshot.scale / args.expected_sling_scale - 1)

    if scale_error > args.scale_tolerance:
        raise RuntimeError("Slingshot scale differs from calibration")

    visual_anchor = state.slingshot.anchor

    control_anchor = type(visual_anchor)(
        visual_anchor.x + args.anchor_offset[0],
        visual_anchor.y + args.anchor_offset[1],
    )

    if not state.frame_size.contains(control_anchor):
        raise RuntimeError("Corrected anchor outside frame")

    state = replace(
        state,
        slingshot=replace(
            state.slingshot,
            anchor=control_anchor,
        ),
    )

    print(f"Visual anchor: {visual_anchor}")
    print(f"Calibrated anchor: {control_anchor}")
    print(f"Anchor correction: {args.anchor_offset}")

    ground_y = estimate_ground(state)

    print(f"Estimated ground: {ground_y:.2f}")

    start = perf_counter()

    result = planner.plan(
        state,
        ground_y=ground_y,
    )

    planning_ms = (perf_counter() - start) * 1000

    print("\n========== STRATEGIC PLANNING ==========")
    print(f"Considered blocks: {len(result.considered_blocks)}")
    print(f"Rejected blocks: {result.rejected_blocks}")
    print(f"Searched targets: {result.planning.searched_targets}")
    print(f"Trajectories: {result.planning.evaluated_trajectories}")
    print(f"Candidates: {result.planning.generated_candidates}")
    print(f"Planning: {planning_ms:.3f} ms")
    print(f"Productive: {result.productive}")

    best = result.best

    if best is None or not result.productive:
        raise RuntimeError("No productive shot available")

    shot = best.candidate

    anchor = Point(
        state.slingshot.anchor.x,
        state.slingshot.anchor.y,
    )

    angle = radians(shot.pullback_angle)

    release = Point(
        anchor.x - shot.pullback_distance * cos(angle),
        anchor.y + shot.pullback_distance * sin(angle),
    )

    mouse.mapper.device_position(anchor)
    mouse.mapper.device_position(release)

    print("\n========== SELECTED SHOT ==========")
    print(f"Target: {shot.target_id}")
    print(f"Distance: {shot.pullback_distance:.4f}")
    print(f"Angle: {shot.pullback_angle:.4f}")
    print(f"Flight time: {shot.flight_time:.4f}")
    print(f"Impact speed: {shot.impact_speed:.3f}")
    print(f"Reward: {best.reward:.3f}")
    print(f"Utility: {best.utility:.3f}")
    print(f"Anchor: {anchor}")
    print(f"Release: {release}")

    save_preview(
        frame,
        result.considered_blocks,
        state.pigs,
        result.coordinates,
        shot,
        launch_model,
        position_model,
        gravity,
        args.output / "preview.png",
    )

    report = {
        "resolution": [width, height],
        "ground_y": ground_y,
        "anchor": [anchor.x, anchor.y],
        "release": [release.x, release.y],
        "slingshot_scale": state.slingshot.scale,
        "bird_count": len(state.birds),
        "pig_count": len(state.pigs),
        "block_count": len(state.blocks),
        "considered_blocks": len(result.considered_blocks),
        "planning_ms": planning_ms,
        "executed": False,
        "shot": {
            "target_id": shot.target_id,
            "distance": shot.pullback_distance,
            "angle": shot.pullback_angle,
            "flight_time": shot.flight_time,
            "impact_speed": shot.impact_speed,
            "reward": best.reward,
            "utility": best.utility,
        },
    }

    report_path = args.output / "report.json"

    def save_report():
        report_path.write_text(json.dumps(report, indent=2))

    save_report()

    if not args.execute:
        print("\nDRY RUN: No bird launched")
        print(f"Results: {args.output}")
        return

    print("\n========== PRE-LAUNCH VALIDATION ==========")

    verify_window(window)

    current = session.game.capture()

    detection = session.game.detector.detect(current)

    if detection.state is not GameState.PLAYING:
        raise RuntimeError("Game is no longer playing")

    verify_scene(frame, current)

    verify_cursor(mouse, release)
    verify_cursor(mouse, anchor)

    verify_window(window)

    current = session.game.capture()

    if session.game.detector.detect(current).state is not GameState.PLAYING:
        raise RuntimeError("Game state changed before launch")

    verify_scene(frame, current)

    print("\n========== EXECUTING SHOT ==========", flush=True)

    recording = record_controlled_launch(
        mouse=mouse,
        capture=session.game.capture,
        anchor=anchor,
        release=release,
        output=args.output / "flight",
        duration=args.record_duration,
        fps=args.record_fps,
    )

    report["executed"] = True
    report["flight_recording"] = recording
    report["release_timestamp_ns"] = recording["release_timestamp_ns"]
    report["release_latency_ms"] = recording["release_latency_ms"]

    save_report()

    print("Bird launched!")
    print("\n========== FLIGHT RECORDING ==========")
    print(f"Frames: {recording['frames']}")
    print(f"FPS: {recording['fps']:.3f}")
    print(f"Duration: {recording['duration']:.3f}s")
    print(f"Release time: {recording['release_time']:.6f}s")
    print(f"Capture median: {recording['median_capture_ms']:.3f} ms")
    print(f"Memory: {recording['memory_bytes'] / 2**20:.2f} MiB")

    print("\n========== POST-SHOT OBSERVATION ==========")

    try:
        settled = session.stabilizer.wait(
            session.game.capture,
            timeout=args.settle_timeout,
        )

        after = settled.frame

        report["settled"] = True

    except TimeoutError:
        after = session.game.capture()

        report["settled"] = False

    save_image(
        args.output / "after.png",
        after,
    )

    detection = session.game.detector.detect(after)

    report["post_shot_state"] = detection.state.value

    print(f"Game state: {detection.state.value}")

    if detection.state is GameState.PLAYING and report["settled"]:
        updated = analyze(
            engine,
            after,
            frame_id=2,
        )

        report["post_shot"] = {
            "birds": len(updated.birds),
            "pigs": len(updated.pigs),
            "blocks": len(updated.blocks),
        }

        print(f"Observed pig count: {len(state.pigs)} -> {len(updated.pigs)}")

        print(f"Observed block count: {len(state.blocks)} -> {len(updated.blocks)}")

    else:
        print("Post-shot world requires further verification")

    save_report()

    print("\n========== SESSION COMPLETE ==========")
    print("Shots executed: 1")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
