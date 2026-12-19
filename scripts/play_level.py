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
from yeet.control.launch_recording import execute_launch, record_controlled_launch
from yeet.control.session import GameSession
from yeet.control.timed_mouse import TimedMouseController
from yeet.control.view_calibration import ViewCalibration
from yeet.planning.adaptive import adaptive_plan
from yeet.planning.experience import ShotExperience
from yeet.planning.world_planner import (
    WorldPlanner,
    WorldPlannerConfig,
)
from yeet.vision.block_pipeline import BlockPipeline
from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotDetector,
)
from yeet.vision.outcome import OutcomeEvaluator
from yeet.vision.perception import PerceptionEngine
from yeet.vision.result_completion import ResultCompletionDetector
from yeet.vision.result_stability import ResultStabilizer
from yeet.vision.score import ScoreRecognizer
from yeet.vision.stability import SceneStabilizer
from yeet.vision.stars import StarRecognizer
from yeet.vision.state import GameState, GameStateDetector
from yeet.world.geometry import SlingshotCoordinates
from yeet.world.state import WorldPhase
from yeet.world.view_transform import normalize_world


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
    from yeet.vision.detectors.hybrid_pigs import HybridPigDetector

    template = cv2.imread(str(args.templates / "slingshot.png"))

    if template is None:
        raise RuntimeError("Slingshot template unavailable")

    locator = AdaptiveSlingshotDetector(template)

    pipeline = BlockPipeline()
    pipeline.warmup()

    pig_directory = args.templates / "pigs"

    pig_detector = HybridPigDetector(pig_directory) if pig_directory.is_dir() else None

    return PerceptionEngine(
        slingshot_detector=locator,
        pig_detector=pig_detector,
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


def prepare_calibrated_scene(
    session,
    engine_factory,
    calibration,
    *,
    frame_id,
    timeout,
    attempts,
    expected_anchor=None,
    anchor_tolerance=8.0,
    auto_scale=False,
):
    if attempts <= 0:
        raise ValueError("Invalid recovery attempt count")

    previous_view = None

    for attempt in range(1, attempts + 1):
        print(f"Camera preparation attempt: {attempt}/{attempts}")

        prepared = session.prepare_scene(timeout=timeout)

        frame = prepared.frame

        height, width = frame.shape[:2]

        if not calibration.matches_resolution(width, height):
            raise RuntimeError("Live resolution differs from calibrated resolution")

        engine = engine_factory()

        state = analyze(
            engine,
            frame,
            frame_id=frame_id,
        )

        if state.slingshot is None:
            previous_view = None
            print("Slingshot unavailable; recovering camera")
            continue

        if state.slingshot.reused:
            previous_view = None
            print("Reused slingshot rejected")
            continue

        observed_scale = state.slingshot.scale
        visual_anchor = state.slingshot.anchor

        if auto_scale:
            if not 0.6 <= observed_scale <= 1.3:
                previous_view = None
                print("Unsupported camera scale")
                continue

            if state.slingshot.score < 0.80:
                previous_view = None
                print("Insufficient slingshot confidence")
                continue

            current_view = (
                observed_scale,
                visual_anchor.x,
                visual_anchor.y,
            )

            if previous_view is None:
                previous_view = current_view
                print("Confirming detected camera scale")
                continue

            previous_scale, previous_x, previous_y = previous_view

            previous_view = current_view

            if (
                abs(observed_scale - previous_scale) > 0.015
                or hypot(
                    visual_anchor.x - previous_x,
                    visual_anchor.y - previous_y,
                )
                > 5.0
            ):
                print("Camera view changed; confirming again")
                continue

        elif not calibration.matches_scale(observed_scale):
            print(f"Unexpected scale: {observed_scale:.4f}; recovering camera")
            continue

        active_calibration = replace(
            calibration,
            scale=observed_scale,
            anchor_offset_x=(calibration.anchor_offset_x * observed_scale),
            anchor_offset_y=(calibration.anchor_offset_y * observed_scale),
        )

        x, y = active_calibration.corrected_anchor(
            visual_anchor.x,
            visual_anchor.y,
        )

        control_anchor = type(visual_anchor)(x, y)

        if expected_anchor is not None:
            anchor_error = hypot(
                control_anchor.x - expected_anchor[0],
                control_anchor.y - expected_anchor[1],
            )

            if anchor_error > anchor_tolerance:
                print(f"Anchor drift: {anchor_error:.3f} px; recovering camera")
                continue

        state = replace(
            state,
            slingshot=replace(
                state.slingshot,
                anchor=control_anchor,
            ),
        )

        if not state.ready_to_plan:
            print("Camera stable but perception incomplete; reobserving")

            if frame_id == 2 and not state.pigs:
                detection = session.game.detect_state()

                if detection.state is GameState.TRANSITION or detection.state.terminal:
                    raise RuntimeError("Outcome changed during perception")

            previous_view = None
            continue

        print(f"Visual anchor: {visual_anchor}")
        print(f"Calibrated anchor: {control_anchor}")
        print("Camera calibration verified")

        return prepared, state

    raise RuntimeError("Unable to restore calibrated gameplay view")


def contextual_shadow(
    args,
    state,
    frame,
    session,
    engine_factory,
    calibration,
    result,
    best,
    launch_model,
    position_model,
    gravity,
):
    from dataclasses import asdict

    from yeet.planning.contextual_memory import ContextualShotMemory, encode_state
    from yeet.planning.world_shadow import WorldShadow, rank_shadow
    from yeet.vision.adaptive_terrain import AdaptiveTerrainSegmenter
    from yeet.world.geometry import Point as WorldPoint

    started = perf_counter()
    shadow = WorldShadow(args.level_id, state, available=args.shadow_available_birds)
    engine = engine_factory()
    warnings = []
    for index in range(2):
        try:
            current = session.game.capture()
            if session.game.detector.detect(current).state is not GameState.PLAYING:
                raise RuntimeError("Game is no longer playing")
            verify_scene(frame, current)
            observed = analyze(engine, current, state.frame_id + index + 1)
            sling = observed.slingshot
            if sling is None or sling.reused:
                raise ValueError("Fresh slingshot unavailable")
            active = replace(
                calibration,
                scale=sling.scale,
                anchor_offset_x=calibration.anchor_offset_x * sling.scale,
                anchor_offset_y=calibration.anchor_offset_y * sling.scale,
            )
            x, y = active.corrected_anchor(sling.anchor.x, sling.anchor.y)
            observed = replace(
                observed,
                slingshot=replace(sling, anchor=WorldPoint(x, y)),
            )
            shadow.observe(observed)
        except (RuntimeError, ValueError) as error:
            warnings.append(str(error))
            break

    memory = ContextualShotMemory()
    if args.contextual_memory is not None:
        memory.load(args.contextual_memory)

    eligible = [best]
    seen = {best.candidate.candidate_id}
    for item in result.planning.ranking.evaluations:
        candidate = item.candidate
        if (
            candidate.candidate_id in seen
            or item.reward <= 0
            or candidate.pullback_distance <= 0
        ):
            continue
        if any(
            abs(candidate.pullback_distance - distance) <= 1.0
            and abs(candidate.pullback_angle - angle) <= 1.0
            for distance, angle in args.exclude_shot
        ):
            continue
        eligible.append(item)
        seen.add(candidate.candidate_id)

    ranked = rank_shadow(shadow.scene, eligible, memory)
    terrain = AdaptiveTerrainSegmenter().reconstruct(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )
    diagnostics = terrain.diagnostics
    coordinates = state.slingshot.coordinates
    collisions = {}
    for item in (
        best,
        next(
            evaluation
            for evaluation in eligible
            if evaluation.candidate.candidate_id == ranked[0].candidate_id
        ),
    ):
        candidate = item.candidate
        if candidate.candidate_id in collisions:
            continue
        angle = radians(candidate.pullback_angle)
        pullback = WorldPoint(
            candidate.pullback_distance * cos(angle),
            candidate.pullback_distance * sin(angle),
        )
        origin = position_model.predict(pullback)
        velocity = launch_model.predict(pullback)
        path = []
        for index in range(201):
            t = candidate.flight_time * index / 200
            path.append(
                coordinates.to_screen(
                    WorldPoint(
                        origin.x + velocity.x * t,
                        origin.y + velocity.y * t - 0.5 * gravity * t**2,
                    )
                )
            )
        collision = terrain.terrain.trajectory_collision(
            path,
            result.radius * coordinates.scale,
        )
        collisions[candidate.candidate_id] = {
            "status": collision.status.value if diagnostics.reliable else "unknown",
            "raw_status": collision.status.value,
        }

    save_image(args.output / "shadow_terrain.png", terrain.terrain.mask * 255)
    report = {
        "mode": "observe",
        "scene": encode_state(shadow.scene),
        "world": shadow.to_dict(),
        "warnings": warnings,
        "memory_records": len(memory),
        "eligible": len(eligible),
        "selected_candidate": best.candidate.candidate_id,
        "recommended_candidate": ranked[0].candidate_id,
        "recommendation_advisory": True,
        "top_candidates": [asdict(item) for item in ranked[:10]],
        "terrain": {
            "reliable": diagnostics.reliable,
            "coverage": diagnostics.coverage,
            "profile_coverage": diagnostics.profile_coverage,
            "warnings": diagnostics.warnings,
            "collisions": collisions,
        },
        "elapsed_ms": (perf_counter() - started) * 1000,
    }
    print("\n========== CONTEXTUAL SHADOW ==========")
    print(f"World: {report['world']}")
    print(f"Memory records: {len(memory)}")
    print(f"Candidates: {len(eligible)}")
    print(f"Baseline: {report['selected_candidate']}")
    print(f"Shadow recommendation: {report['recommended_candidate']}")
    print(f"Terrain: {report['terrain']}")
    print(f"Shadow: {report['elapsed_ms']:.3f} ms")
    print("Preserving original strategy selection")
    return report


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
        default=None,
    )

    parser.add_argument(
        "--scale-tolerance",
        type=float,
        default=0.03,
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
        default=(0.0, 7.5),
    )

    parser.add_argument(
        "--camera-attempts",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--outcome-timeout",
        type=float,
        default=30.0,
    )

    parser.add_argument(
        "--digit-templates",
        type=Path,
        default=Path("data/calibration/score_digits/train"),
    )

    parser.add_argument(
        "--record-flight",
        action="store_true",
    )

    parser.add_argument(
        "--shot-rank",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--exclude-shot",
        nargs=2,
        type=float,
        action="append",
        default=[],
    )

    parser.add_argument(
        "--experience",
        type=Path,
    )

    parser.add_argument(
        "--expected-anchor",
        type=float,
        nargs=2,
    )

    parser.add_argument(
        "--anchor-tolerance",
        type=float,
        default=8.0,
    )

    parser.add_argument("--contextual-shadow", action="store_true")
    parser.add_argument("--level-id")
    parser.add_argument("--contextual-memory", type=Path)
    parser.add_argument("--shadow-available-birds", type=int)

    args = parser.parse_args()

    if args.contextual_shadow and not args.level_id:
        parser.error("--contextual-shadow requires --level-id")
    if args.shadow_available_birds is not None and args.shadow_available_birds <= 0:
        parser.error("Available bird count must be positive")

    if not isfinite(args.anchor_tolerance) or args.anchor_tolerance <= 0:
        parser.error("Invalid anchor tolerance")

    if args.expected_anchor is not None and not all(
        isfinite(value) for value in args.expected_anchor
    ):
        parser.error("Invalid expected anchor")

    if args.shot_rank < 0:
        parser.error("Shot rank must be non-negative")

    if args.output.exists():
        parser.error("Output directory already exists")

    if args.expected_sling_scale is not None and (
        not isfinite(args.expected_sling_scale) or args.expected_sling_scale <= 0
    ):
        parser.error("Invalid expected slingshot scale")

    if args.expected_anchor is not None and args.expected_sling_scale is None:
        args.expected_sling_scale = 1.0

    if not isfinite(args.scale_tolerance) or not 0 <= args.scale_tolerance < 1:
        parser.error("Invalid scale tolerance")

    (
        gravity,
        launch_model,
        position_model,
        position_rmse,
        domain,
    ) = load_models(args.calibration)

    calibration = ViewCalibration(
        width=args.expected_size[0],
        height=args.expected_size[1],
        scale=args.expected_sling_scale or 1.0,
        scale_tolerance=args.scale_tolerance,
        anchor_offset_x=args.anchor_offset[0],
        anchor_offset_y=args.anchor_offset[1],
    )

    if args.camera_attempts <= 0:
        parser.error("Camera attempts must be positive")

    if not isfinite(args.outcome_timeout) or args.outcome_timeout <= 0:
        parser.error("Invalid outcome timeout")

    def engine_factory():
        return create_perception(args)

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

    detector = session.game.detector

    if any(
        template is None
        for template in (
            detector.victory_template,
            detector.defeat_template,
            detector.transition_template,
        )
    ):
        raise RuntimeError("Required game-state templates missing")

    completion = ResultCompletionDetector(args.templates / "result_best.png")

    evaluator = OutcomeEvaluator(
        detector=detector,
        completion=completion,
        stars=StarRecognizer(),
        score=ScoreRecognizer.from_directory(args.digit_templates),
    )

    print("Outcome recognition initialized")

    print("\n========== SCENE PREPARATION ==========")
    print("Focusing, resuming and zooming out...", flush=True)

    prepared, state = prepare_calibrated_scene(
        session,
        engine_factory,
        calibration,
        frame_id=1,
        timeout=args.prepare_timeout,
        attempts=args.camera_attempts,
        expected_anchor=args.expected_anchor,
        anchor_tolerance=args.anchor_tolerance,
        auto_scale=args.expected_sling_scale is None,
    )

    frame = prepared.frame
    height, width = frame.shape[:2]

    print(f"Resolution: {width}x{height}")
    print(f"Preparation stability: {prepared.elapsed_seconds:.3f}s")
    print(f"Stable frames: {prepared.consecutive_stable}")

    verify_window(window)

    args.output.mkdir(parents=True)

    save_image(args.output / "before.png", frame)

    if not state.ready_to_plan:
        raise RuntimeError("World is not ready for planning")

    if state.loaded_bird is None:
        raise RuntimeError("Loaded bird unavailable")

    ground_y = estimate_ground(state)

    canonical = normalize_world(
        state,
        ground_y,
    )

    planning_state = canonical.state

    print(f"Estimated screen ground: {ground_y:.2f}")
    print(f"Canonical ground: {canonical.ground_y:.2f}")
    print(f"Camera scale: {canonical.scale:.4f}")
    print(
        f"Canonical resolution: "
        f"{planning_state.frame_size.width}x"
        f"{planning_state.frame_size.height}"
    )

    start = perf_counter()

    result = planner.plan(
        planning_state,
        ground_y=canonical.ground_y,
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

    if not hasattr(result.planning.ranking, "evaluations"):
        raise RuntimeError("Planner ranking interface has changed")

    experiences = ()

    if args.experience is not None:
        experiences = tuple(
            ShotExperience(**item)
            for item in json.loads(args.experience.read_text(encoding="utf-8"))
        )

    if experiences:
        best = adaptive_plan(
            planning_state,
            result,
            planner,
            experiences,
            args.exclude_shot,
        )

        if best is None:
            raise RuntimeError("Adaptive strategy pool exhausted")

        print("Strategy: adaptive")

    else:
        productive = []

        for evaluation in result.planning.ranking.evaluations:
            if evaluation.reward <= 0:
                continue

            candidate = evaluation.candidate

            duplicate = any(
                abs(candidate.pullback_distance - distance) <= 1.0
                and abs(candidate.pullback_angle - angle) <= 1.0
                for distance, angle in args.exclude_shot
            )

            if not duplicate:
                productive.append(evaluation)

        print(f"Available strategies: {len(productive)}")

        if args.shot_rank >= len(productive):
            raise RuntimeError("No unexplored productive shot available")

        best = productive[args.shot_rank]

        print(f"Selected strategy rank: {args.shot_rank}")

    from os import environ

    dynamic_mode = environ.get("YEET_DYNAMIC_MODE", "off")
    dynamic_report = None

    if dynamic_mode not in {"off", "observe", "select"}:
        raise ValueError("Invalid YEET_DYNAMIC_MODE")

    if dynamic_mode != "off":
        from yeet.physics.simulation_adapter import build_simulation_scene
        from yeet.planning.dynamic_ranking import (
            DynamicRankingConfig,
            rerank_dynamic,
        )

        print("\n========== DYNAMIC SHOT EVALUATION ==========")

        scene = build_simulation_scene(
            planning_state,
            result.considered_blocks,
            result.ground_y,
        )

        eligible = [best]

        for evaluation in result.planning.ranking.evaluations:
            candidate = evaluation.candidate

            duplicate = any(
                abs(candidate.pullback_distance - distance) <= 1.0
                and abs(candidate.pullback_angle - angle) <= 1.0
                for distance, angle in args.exclude_shot
            )

            if duplicate or evaluation is best:
                continue

            if candidate.target_id is None:
                continue

            eligible.append(evaluation)

        configuration = DynamicRankingConfig(
            shortlist_size=int(environ.get("YEET_DYNAMIC_SHORTLIST", "5")),
        )

        dynamic_result = rerank_dynamic(
            scene,
            eligible,
            launch_model,
            position_model,
            result.radius,
            gravity=gravity,
            config=configuration,
        )

        dynamic_report = dynamic_result.to_dict()
        dynamic_report["mode"] = dynamic_mode

        print(f"Dynamic runtime: {dynamic_result.runtime_ms:.3f} ms")

        print(f"Baseline removed: {sorted(dynamic_result.baseline_removed)}")

        for item in dynamic_result.evaluations:
            print(
                f"Target={item.candidate.target_id} | "
                f"Distance={item.candidate.pullback_distance:.2f} | "
                f"Angle={item.candidate.pullback_angle:.2f} | "
                f"Analytical={item.analytical.utility:.1f} | "
                f"Dynamic={item.dynamic_utility:.1f} | "
                f"Combined={item.combined_utility:.1f} | "
                f"Pigs={len(item.eliminated_pigs)} | "
                f"Blocks={len(item.destroyed_blocks)} | "
                f"Reliable={item.reliable}"
            )

        recommended = dynamic_result.best

        if recommended is not None:
            dynamic_report["recommended"] = recommended.to_dict()

            print(
                f"Dynamic recommendation: "
                f"{recommended.candidate.pullback_distance:.2f}, "
                f"{recommended.candidate.pullback_angle:.2f}"
            )

            if (
                dynamic_mode == "select"
                and not experiences
                and args.shot_rank == 0
                and all(item.reliable for item in dynamic_result.evaluations)
            ):
                best = recommended.analytical
                print("Dynamic recommendation selected")
            else:
                print("Preserving original strategy selection")

        dynamic_report["selected_candidate"] = best.candidate.candidate_id

    shadow_report = None
    if args.contextual_shadow:
        try:
            shadow_report = contextual_shadow(
                args,
                state,
                frame,
                session,
                engine_factory,
                calibration,
                result,
                best,
                launch_model,
                position_model,
                gravity,
            )
        except (
            RuntimeError,
            ValueError,
            OSError,
            KeyError,
            TypeError,
            cv2.error,
        ) as error:
            shadow_report = {"mode": "observe", "error": str(error)}
            print(f"Contextual shadow unavailable: {error}")

    shot = best.candidate

    anchor = Point(
        state.slingshot.anchor.x,
        state.slingshot.anchor.y,
    )

    angle = radians(shot.pullback_angle)

    screen_distance = canonical.screen_pullback(shot.pullback_distance)

    release = Point(
        anchor.x - screen_distance * cos(angle),
        anchor.y + screen_distance * sin(angle),
    )

    mouse.mapper.device_position(anchor)
    mouse.mapper.device_position(release)

    print("\n========== SELECTED SHOT ==========")
    print(f"Target: {shot.target_id}")
    print(f"Distance: {shot.pullback_distance:.4f}")
    print(f"Screen pullback: {screen_distance:.4f}")
    print(f"Angle: {shot.pullback_angle:.4f}")
    print(f"Flight time: {shot.flight_time:.4f}")
    print(f"Impact speed: {shot.impact_speed:.3f}")
    print(f"Reward: {best.reward:.3f}")
    print(f"Utility: {best.utility:.3f}")
    print(f"Anchor: {anchor}")
    print(f"Release: {release}")

    considered_ids = {block.id for block in result.considered_blocks}

    screen_blocks = tuple(block for block in state.blocks if block.id in considered_ids)

    screen_coordinates = SlingshotCoordinates(
        origin=state.slingshot.anchor,
        scale=canonical.scale,
    )

    save_preview(
        frame,
        screen_blocks,
        state.pigs,
        screen_coordinates,
        shot,
        launch_model,
        position_model,
        gravity,
        args.output / "preview.png",
    )

    report = {
        "resolution": [width, height],
        "ground_y": ground_y,
        "canonical_ground_y": canonical.ground_y,
        "coordinate_system": "canonical",
        "canonical_resolution": [
            planning_state.frame_size.width,
            planning_state.frame_size.height,
        ],
        "anchor": [anchor.x, anchor.y],
        "release": [release.x, release.y],
        "slingshot_scale": state.slingshot.scale,
        "bird_count": len(state.birds),
        "pig_count": len(state.pigs),
        "block_count": len(state.blocks),
        "considered_blocks": len(result.considered_blocks),
        "planning_ms": planning_ms,
        "executed": False,
        "adaptive": bool(experiences),
        "experience_count": len(experiences),
        "level_result": None,
        "dynamic_ranking": dynamic_report,
        "contextual_shadow": shadow_report,
        "shot": {
            "target_id": shot.target_id,
            "distance": shot.pullback_distance,
            "screen_distance": screen_distance,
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

    if args.record_flight:
        recording = record_controlled_launch(
            mouse=mouse,
            capture=session.game.capture,
            anchor=anchor,
            release=release,
            output=args.output / "flight",
            duration=args.record_duration,
            fps=args.record_fps,
        )

        report["flight_recording"] = recording
        report["release_timestamp_ns"] = recording["release_timestamp_ns"]
        report["release_latency_ms"] = recording["release_latency_ms"]

    else:
        launch_started = perf_counter()

        event = execute_launch(
            mouse,
            anchor,
            release,
            delay=0.0,
        )

        report["flight_recording"] = None
        report["release_timestamp_ns"] = event.timestamp_ns
        report["release_latency_ms"] = event.duration_ms
        report["release_uncertainty_ms"] = event.uncertainty_ms
        report["launch_ms"] = (perf_counter() - launch_started) * 1000

    report["executed"] = True
    report["record_flight"] = args.record_flight
    report["strategy_rank"] = args.shot_rank

    save_report()

    print("Bird launched!")

    if not args.record_flight:
        print("Lightweight execution: flight recording disabled")

        wait_time = max(3.0, shot.flight_time + 2.0)

        print(f"Initial flight observation wait: {wait_time:.3f}s")

        sleep(wait_time)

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

    save_report()

    if not report["settled"]:
        print("Scene unstable; further gameplay blocked")

    else:
        try:
            outcome = session.wait_for_outcome(
                timeout=args.outcome_timeout,
                transition_seen=(detection.state is GameState.TRANSITION),
            )

            report["outcome_state"] = outcome.state.value

            print(f"Resolved outcome: {outcome.state.value}")

            if outcome.state is GameState.PLAYING:
                try:
                    print("Restoring calibrated camera")

                    recovered, updated = prepare_calibrated_scene(
                        session,
                        engine_factory,
                        calibration,
                        frame_id=2,
                        timeout=args.prepare_timeout,
                        attempts=args.camera_attempts,
                        auto_scale=args.expected_sling_scale is None,
                    )

                    save_image(
                        args.output / "recovered.png",
                        recovered.frame,
                    )

                    report["post_shot"] = {
                        "birds": len(updated.birds),
                        "pigs": len(updated.pigs),
                        "blocks": len(updated.blocks),
                        "ready_to_plan": updated.ready_to_plan,
                        "slingshot_scale": updated.slingshot.scale,
                    }

                    print(
                        f"Observed pig count: {len(state.pigs)} -> {len(updated.pigs)}"
                    )

                    print(
                        f"Observed block count: "
                        f"{len(state.blocks)} -> {len(updated.blocks)}"
                    )

                except (RuntimeError, TimeoutError):
                    latest = session.game.detect_state()

                    if (
                        latest.state is not GameState.TRANSITION
                        and not latest.state.terminal
                    ):
                        raise

                    print("Late terminal outcome detected")

                    outcome = session.wait_for_outcome(
                        timeout=args.outcome_timeout,
                        transition_seen=True,
                    )

                    report["outcome_state"] = outcome.state.value

                    print(f"Late outcome: {outcome.state.value}")

                else:
                    latest = session.game.detect_state()

                    if latest.state is GameState.TRANSITION or latest.state.terminal:
                        print("Outcome changed during camera recovery")

                        outcome = session.wait_for_outcome(
                            timeout=args.outcome_timeout,
                            transition_seen=True,
                        )

                        report["outcome_state"] = outcome.state.value

                        print(f"Late outcome: {outcome.state.value}")

            if outcome.state.terminal:
                final = session.game.capture()

                save_image(
                    args.output / "result_initial.png",
                    final,
                )

                if outcome.state is GameState.VICTORY:
                    print("Waiting for results animation...")

                    def log_result_sample(
                        _frame,
                        elapsed,
                        coverage,
                        ratio,
                        stable,
                    ):
                        values = ", ".join(f"{value:.2%}" for value in coverage)

                        print(
                            f"Results: {elapsed:.2f}s | "
                            f"Stars: [{values}] | "
                            f"Changed: {ratio:.3%} | "
                            f"Stable: {stable}"
                        )

                    stabilized = ResultStabilizer().wait(
                        session.game.capture,
                        is_victory=lambda frame: (
                            session.game.detector.detect(frame).state
                            is GameState.VICTORY
                        ),
                        on_sample=log_result_sample,
                        is_complete=completion.detected,
                    )

                    final = stabilized.frame

                    report["result_stability"] = {
                        "elapsed_seconds": stabilized.elapsed_seconds,
                        "samples": stabilized.samples,
                        "consecutive_stable": stabilized.consecutive_stable,
                        "changed_ratio": stabilized.changed_ratio,
                        "star_coverages": stabilized.star_coverages,
                    }

                    print("Victory results stabilized")

                save_image(
                    args.output / "result.png",
                    final,
                )

                evaluated = evaluator.evaluate(
                    final,
                    stabilized=outcome.state is GameState.VICTORY,
                )

                if evaluated.state is not outcome.state:
                    raise RuntimeError("Terminal state changed during evaluation")

                report["level_result"] = evaluated.to_dict()

                print("\n========== LEVEL RESULT ==========")
                print(f"State: {evaluated.state.value}")
                print(f"Complete: {evaluated.complete}")
                print(f"Stars: {evaluated.stars}")
                print(f"Score: {evaluated.score}")
                print(f"Score confidence: {evaluated.score_confidence}")
                print(f"Mastered: {evaluated.mastered}")
                print(f"Recommended action: {evaluated.action.value}")
                print(f"Reason: {evaluated.reason}")

                save_report()

            elif outcome.state is not GameState.PLAYING:
                print("Post-shot game is paused")

        except (RuntimeError, TimeoutError, ValueError) as error:
            report["level_result"] = None
            report["recovery_error"] = str(error)
            print(f"Post-shot recovery stopped: {error}")

    save_report()

    print("\n========== SESSION COMPLETE ==========")
    print("Shots executed: 1")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
