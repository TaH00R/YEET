import argparse
import json
from dataclasses import asdict, replace
from functools import partial
from math import cos, hypot, isfinite, radians, sin
from os import environ
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np
from live_ability_shadow import plan_frame as plan_ability_frame
from plan_level import save_preview
from routed_gameplay import recover_world
from shoot_at import load_models

from yeet.capture.screen import capture_frame
from yeet.capture.window import (
    find_game_window,
    focus_game_window,
    is_game_focused,
)
from yeet.control.active_perception import ActivePerception
from yeet.control.aim_correction import TurnedLaunchModel, aim_errors, trail_points
from yeet.control.camera import CameraController
from yeet.control.camera_inspection import CameraInspector
from yeet.control.chuck_activation import (
    execute_chuck_activation,
    launch_observed,
)
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
    Point,
    PullbackDelivery,
)
from yeet.control.game import GameController
from yeet.control.launch_recording import execute_launch, record_controlled_launch
from yeet.control.launch_verification import LaunchVerifier
from yeet.control.local_pig_verification import reverify_pig_count
from yeet.control.mastery import opening_scene, validate_opening
from yeet.control.scene_inventory import retained_pig_count
from yeet.control.session import GameSession
from yeet.control.shot_lifecycle import ShotLifecycle, ShotObservation
from yeet.control.spatial_inventory import (
    InventoryFrame,
    confirm_loaded_reference,
    resolve_spatial_inventory,
    retain_loaded_reference,
)
from yeet.control.terminal_capture import TerminalCapture
from yeet.control.timed_mouse import TimedMouseController
from yeet.control.view_calibration import ViewCalibration
from yeet.physics.input_quantization import (
    DeliveredLaunchModel,
    DeliveredPositionModel,
)
from yeet.planning.ability_planner import candidate_projectile
from yeet.planning.adaptive import adaptive_plan, evaluate_parameters
from yeet.planning.evaluation import DEFAULT_EVALUATION_CONFIG
from yeet.planning.experience import ShotExperience
from yeet.planning.selected_ability import select_ability_strategy
from yeet.planning.world_planner import (
    WorldPlanner,
    WorldPlannerConfig,
)
from yeet.vision.hills import hill_boxes, hill_mask
from yeet.vision.inspection_perception import InspectionPigPerception
from yeet.vision.outcome import OutcomeEvaluator
from yeet.vision.production import create_production_perception
from yeet.vision.result_completion import ResultCompletionDetector
from yeet.vision.result_stability import ResultStabilizer
from yeet.vision.routed_recovery import (
    recover_transient_pigs,
    resolve_loaded_species,
    stabilize_boxes,
)
from yeet.vision.score import ScoreRecognizer
from yeet.vision.stability import SceneStabilizer
from yeet.vision.stars import StarRecognizer
from yeet.vision.state import GameState, GameStateDetector
from yeet.world.abilities import initial_ability_state
from yeet.world.geometry import SlingshotCoordinates
from yeet.world.state import WorldPhase
from yeet.world.view_transform import normalize_world

POST_SHOT_OBSERVATIONS = 16
POST_SHOT_REFRESHES = 2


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


def capture_matching_scene(game, reference, attempts=24, interval=0.5):
    if attempts < 1 or interval < 0:
        raise ValueError("Invalid scene matching budget")

    for attempt in range(attempts):
        if attempt:
            sleep(interval)

        frame = game.capture()
        state = game.detector.detect(frame).state

        if state.terminal:
            return None

        if state is not GameState.PLAYING:
            continue

        try:
            verify_scene(reference, frame)
        except RuntimeError:
            continue

        return frame

    return None


def refresh_settled_scene(game, prepare, refreshes):
    if refreshes >= POST_SHOT_REFRESHES:
        return None

    if game.detect_state().state is not GameState.PLAYING:
        return None

    print("Scene kept moving after the shot; observing it again")

    return prepare()


def capture_planned_scene(game, window, reference):
    verify_window(window)

    frame = capture_matching_scene(game, reference)

    if frame is None:
        raise RuntimeError("Scene changed after planning")

    verify_window(window)

    return frame


PIG_CONFIRMATION_SAMPLES = 3
PIG_CONFIRMATION_INTERVAL = 0.25


def estimate_ground(state):
    if state.slingshot is None:
        raise RuntimeError("Slingshot unavailable")

    sling = state.slingshot.bbox
    right = sling.x + sling.width

    supported = [
        entity.bbox.y + entity.bbox.height
        for entity in (*state.pigs, *state.blocks)
        if entity.bbox.x > right
    ]

    return float(
        min(
            max(sling.y + sling.height, *supported, sling.y),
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
    refined = environ.get("YEET_REFINED_PERCEPTION", "0") == "1"
    print(f"Perception backend: {'refined' if refined else 'legacy'}")
    return create_production_perception(
        templates=args.templates,
        sprites=Path("data/assets/game_sprites"),
        refined=refined,
        include_blocks=True,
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

    if environ.get("YEET_ROUTED_PERCEPTION", "0") == "1":
        state = recover_world(engine, state, frame)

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

    result = engine.last_entity_result

    if result is not None:
        timings = result.timings

        print("\n========== PERCEPTION PROFILING ==========")

        stages = (
            ("HSV conversion", timings.conversion_ms),
            ("Bird detection", timings.birds_ms),
            ("Pig detection", timings.pigs_ms),
            ("Association", timings.association_ms),
            ("Bird recovery", timings.recovery_ms),
            ("Terrain", timings.terrain_ms),
            ("Verification", timings.verification_ms),
            ("Reconciliation", timings.reconciliation_ms),
        )

        for name, duration in stages:
            print(f"{name:20s}: {duration:9.3f} ms")

        print(f"Entity pipeline: {timings.total_ms:.3f} ms")
        print(f"Other processing: {elapsed - timings.total_ms:.3f} ms")

        print("\n========== ENTITY ACCOUNTING ==========")
        print(f"Raw birds: {result.raw_bird_count}")
        print(f"Associated birds: {result.associated_bird_count}")
        print(f"Recovered candidates: {result.recovered_candidates}")
        print(f"Raw pigs: {result.raw_pig_count}")
        print(f"Verified birds: {result.bird_count}")
        print(f"Verified pigs: {result.pig_count}")
        print(f"Suppressed fragments: {result.suppressed_fragments}")

        print("\n========== VERIFIED ENTITIES ==========")

        for entity in result.verification.entities:
            print(
                f"{entity.kind:10s} "
                f"bbox={entity.bbox} "
                f"score={entity.score:.4f} "
                f"margin={entity.margin:.4f} "
                f"context={entity.context}"
            )

        print("\n========== REJECTED ENTITIES ==========")

        for rejected in result.verification.rejected:
            print(
                f"{rejected.candidate.kind:10s} "
                f"bbox={rejected.candidate.bbox} "
                f"best={rejected.best_kind} "
                f"score={rejected.best_score} "
                f"reason={rejected.reason}"
            )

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
    active_perception=None,
    diagnostic_directory=None,
):
    if attempts <= 0:
        raise ValueError("Invalid recovery attempt count")

    previous_view = None
    incomplete = False
    last_reason = "camera_unconfirmed"

    if active_perception is not None:
        active_perception.begin_turn()
        active_perception.end_turn()

    for attempt in range(1, attempts + 1):
        print(f"Camera preparation attempt: {attempt}/{attempts}")

        prepared = session.prepare_scene(
            timeout=timeout,
            zoom_out=previous_view is None or auto_scale,
        )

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

        if diagnostic_directory is not None and not state.ready_to_plan:
            save_image(
                diagnostic_directory / f"attempt_{attempt:02d}.png",
                frame,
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
            previous_view = None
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
                previous_view = None
                print(f"Anchor drift: {anchor_error:.3f} px; recovering camera")
                continue

        previous_view = (
            observed_scale,
            visual_anchor.x,
            visual_anchor.y,
        )

        state = replace(
            state,
            slingshot=replace(
                state.slingshot,
                anchor=control_anchor,
            ),
        )

        if (
            active_perception is not None
            and engine.last_entity_result is not None
            and state.loaded_bird is not None
        ):
            active_perception.enabled = True
            active_perception.restored_frame = None

            try:
                state = analyze(
                    engine,
                    frame,
                    frame_id=frame_id,
                )
            finally:
                active_perception.end_turn()

            if active_perception.restored_frame is not None:
                verify_scene(
                    frame,
                    active_perception.restored_frame,
                )

            if state.slingshot is None:
                previous_view = None
                continue

            state = replace(
                state,
                slingshot=replace(
                    state.slingshot,
                    anchor=control_anchor,
                ),
            )

        if not state.ready_to_plan:
            incomplete = True

            last_reason = (
                "loaded_bird_unverified"
                if state.loaded_bird is None
                else "pigs_unverified"
                if not state.pigs
                else "world_not_ready"
            )

            print(f"Camera stable; reobserving without zoom: {last_reason}")

            if frame_id == 2 and not state.pigs:
                detection = session.game.detect_state()

                if detection.state is GameState.TRANSITION or detection.state.terminal:
                    raise RuntimeError("Outcome changed during perception")

            continue

        print(f"Visual anchor: {visual_anchor}")
        print(f"Calibrated anchor: {control_anchor}")
        print("Camera calibration verified")

        return prepared, state

    if incomplete and previous_view is not None:
        raise RuntimeError(
            f"Calibrated view ready but perception unresolved: {last_reason}"
        )

    raise RuntimeError("Unable to restore calibrated gameplay view")


def resolve_interrupted_outcome(session, observe, timeout):
    outcome = session.wait_for_outcome(
        timeout=timeout,
        observe=observe,
    )

    return outcome if outcome.state.terminal else None


def evaluate_ability_shadow(
    planner,
    state,
    ground_y,
    ordinary,
):
    bird = state.loaded_bird

    if bird is None:
        return {
            "status": "missing_loaded_bird",
            "execution_authorized": False,
        }

    if bird.ability.ability.value in ("none", "unknown"):
        return {
            "status": "no_supported_ability",
            "ability": bird.ability.ability.value,
            "execution_authorized": False,
        }

    loaded = replace(
        bird,
        ability_state=initial_ability_state(bird.ability),
    )

    shadow_state = replace(
        state,
        birds=tuple(loaded if item.id == bird.id else item for item in state.birds),
    )

    result, *_ = plan_ability_frame(
        planner,
        shadow_state,
        ground_y,
    )

    result["mode"] = "shadow"
    result["execution_authorized"] = False

    result["ordinary_selected"] = {
        "distance": ordinary.candidate.pullback_distance,
        "angle": ordinary.candidate.pullback_angle,
        "utility": ordinary.utility,
    }

    return result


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
        default=10,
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
        "--aim-correction",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--replay-shot",
        nargs=2,
        type=float,
    )

    parser.add_argument(
        "--replay-pigs",
        type=int,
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

    parser.add_argument(
        "--expected-birds",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--opening-guard",
        type=Path,
    )

    args = parser.parse_args()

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

    perception_engine = create_perception(args)

    def engine_factory():
        return perception_engine

    planner = WorldPlanner(
        launch_model=launch_model,
        position_model=position_model,
        gravity=gravity,
        domain=domain,
        config=WorldPlannerConfig(
            min_block_score=args.min_block_score,
            scale_projectile_mass=True,
        ),
    )

    print("========== INITIALIZATION ==========")
    print(f"Gravity: {gravity:.6f}")
    print(f"Position RMSE: {position_rmse:.3f} px")

    window, mouse, session = create_session(args)

    active_perception = None

    if environ.get("YEET_ACTIVE_PERCEPTION", "0") == "1":
        entity_engine = perception_engine.entity_engine

        if entity_engine is None:
            raise RuntimeError("Active perception requires refined perception")

        active_perception = ActivePerception(
            inspector=CameraInspector(
                CameraController(mouse),
                session.game.capture,
            ),
            perception=InspectionPigPerception(
                verifier=entity_engine.verifier,
                sprite_detector=entity_engine.pig_detector.sprite_detector,
            ),
        )

        perception_engine.pig_inspection = active_perception.inspect

        print("Active perception enabled")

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
        active_perception=active_perception,
        diagnostic_directory=args.output / "preparation",
    )

    frame = prepared.frame
    height, width = frame.shape[:2]

    print(f"Resolution: {width}x{height}")
    print(f"Preparation stability: {prepared.elapsed_seconds:.3f}s")
    print(f"Stable frames: {prepared.consecutive_stable}")

    verify_window(window)

    args.output.mkdir(parents=True, exist_ok=True)

    save_image(args.output / "before.png", frame)

    if not state.ready_to_plan:
        raise RuntimeError("World is not ready for planning")

    if state.loaded_bird is None:
        raise RuntimeError("Loaded bird unavailable")

    pig_samples = []

    for index in range(PIG_CONFIRMATION_SAMPLES):
        sleep(PIG_CONFIRMATION_INTERVAL)
        image = capture_planned_scene(session.game, window, frame)

        pig_samples.append(analyze(perception_engine, image, frame_id=70 + index))

    detected_pigs = len(state.pigs)
    detected_species = state.loaded_bird.species
    state = resolve_loaded_species(state, pig_samples)

    if state.loaded_bird.species is not detected_species:
        print(
            f"Loaded bird corrected: {detected_species.value} -> "
            f"{state.loaded_bird.species.value}"
        )

    state = stabilize_boxes(state, pig_samples)
    state = recover_transient_pigs(state, pig_samples)

    print(f"Pig confirmation: {detected_pigs} -> {len(state.pigs)}")

    ground_y = estimate_ground(state)

    canonical = normalize_world(
        state,
        ground_y,
    )

    planning_state = canonical.state

    delivery = PullbackDelivery(
        mouse.mapper,
        Point(state.slingshot.anchor.x, state.slingshot.anchor.y),
        canonical.scale,
    )

    launch_model = DeliveredLaunchModel(launch_model, delivery)
    position_model = DeliveredPositionModel(position_model, delivery)

    nominal_launch_model = launch_model
    launch_model = TurnedLaunchModel(launch_model, args.aim_correction)
    planner.launch_model = launch_model
    planner.position_model = position_model

    opening = None

    if args.opening_guard is not None:
        opening = opening_scene(planning_state)

        (args.output / "opening_scene.json").write_text(json.dumps(opening, indent=2))

        guard = json.loads(args.opening_guard.read_text(encoding="utf-8"))

        validate_opening(opening, guard)

        print("Opening scene validated")

    print(f"Estimated screen ground: {ground_y:.2f}")
    print(f"Canonical ground: {canonical.ground_y:.2f}")
    print(f"Camera scale: {canonical.scale:.4f}")
    print(
        f"Canonical resolution: "
        f"{planning_state.frame_size.width}x"
        f"{planning_state.frame_size.height}"
    )

    start = perf_counter()

    loaded = planning_state.loaded_bird.bbox

    terrain = hill_boxes(
        hill_mask(frame),
        state.slingshot,
        canonical.scale,
        min(loaded.width, loaded.height) / 2,
    )

    result = planner.plan(
        planning_state,
        ground_y=canonical.ground_y,
        terrain=terrain,
    )

    planning_ms = (perf_counter() - start) * 1000

    print("\n========== STRATEGIC PLANNING ==========")
    print(f"Considered blocks: {len(result.considered_blocks)}")
    print(f"Rejected blocks: {result.rejected_blocks}")
    print(f"Terrain obstacles: {len(result.terrain)}")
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

    replayed = None

    if args.replay_shot is not None and args.replay_pigs in (None, len(state.pigs)):
        replayed = evaluate_parameters(
            planning_state,
            result,
            planner,
            args.replay_shot,
            1
            + max(
                (
                    item.candidate.candidate_id
                    for item in result.planning.ranking.evaluations
                ),
                default=-1,
            ),
        )

    if replayed is not None:
        best = replayed

        print("Strategy: replay")

    elif experiences:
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

        if not productive and args.opening_guard is None:
            productive = [
                evaluation
                for evaluation in result.planning.ranking.evaluations
                if evaluation.reward > 0
            ]

            print("Every productive shot was already fired; allowing a repeat")

        print(f"Available strategies: {len(productive)}")

        if args.shot_rank >= len(productive):
            raise RuntimeError("No unexplored productive shot available")

        best = productive[args.shot_rank]

        print(f"Selected strategy rank: {args.shot_rank}")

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

    ability_mode = environ.get(
        "YEET_ABILITY_MODE",
        "standard",
    )

    selected_ability = None
    activation_intent = None
    ordinary_selected = best

    if ability_mode == "experimental" and not args.record_flight:
        best, selected_ability, activation_intent = select_ability_strategy(
            planner,
            planning_state,
            result,
            best,
            profile_verified=(environ.get("YEET_STANDARD_ABILITIES", "0") == "1"),
            allow_alternative=(
                replayed is None
                and args.shot_rank == 0
                and dynamic_mode != "select"
                and (
                    not experiences
                    or best.reward < DEFAULT_EVALUATION_CONFIG.pig_reward
                )
            ),
            excluded=args.exclude_shot,
        )

    if isinstance(dynamic_report, dict):
        dynamic_report["executed_candidate"] = best.candidate.candidate_id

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
        "opening_scene": opening,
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
        "launch_started": False,
        "adaptive": bool(experiences),
        "experience_count": len(experiences),
        "replayed": replayed is not None,
        "aim_correction": args.aim_correction,
        "level_result": None,
        "dynamic_ranking": dynamic_report,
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

    if ability_mode == "experimental":
        print("\\n========== EXPERIMENTAL ABILITY PLANNING ==========")

        report["ability_execution"] = {
            "status": (
                "planned" if activation_intent is not None else "ordinary_fallback"
            ),
            "ability": (
                activation_intent.ability.value
                if activation_intent is not None
                else None
            ),
            "activation_time": (
                activation_intent.activation_time
                if activation_intent is not None
                else None
            ),
            "ordinary_launch_preserved": (
                best.candidate.candidate_id == ordinary_selected.candidate.candidate_id
            ),
            "ordinary_candidate": ordinary_selected.candidate.candidate_id,
            "selected_candidate": best.candidate.candidate_id,
            "ordinary_utility": ordinary_selected.utility,
            "ability_utility": (
                selected_ability.search.best.score
                if selected_ability is not None
                else None
            ),
            "ability_reward": (
                selected_ability.search.best.evaluation.reward
                if selected_ability is not None
                else None
            ),
            "ability_gain": (
                selected_ability.search.gain if selected_ability is not None else None
            ),
            "activation_input_sent": False,
            "activation_effect_verified": False,
        }

        print(json.dumps(report["ability_execution"], indent=2))

    if ability_mode == "shadow":
        print("\n========== ABILITY SHADOW PLANNING ==========")

        try:
            ability_shadow = evaluate_ability_shadow(
                planner,
                state,
                ground_y,
                best,
            )
        except (RuntimeError, ValueError, OSError) as error:
            ability_shadow = {
                "status": "error",
                "error": str(error),
                "execution_authorized": False,
            }

        report["ability_shadow"] = ability_shadow

        print(json.dumps(ability_shadow, indent=2))

    report["ability_mode"] = ability_mode

    report_path = args.output / "report.json"

    def save_report():
        report_path.write_text(json.dumps(report, indent=2))

    save_report()

    if not args.execute:
        print("\nDRY RUN: No bird launched")
        print(f"Results: {args.output}")
        return

    print("\\n========== INITIAL INVENTORY CONFIRMATION ==========")
    initial_frames = [
        InventoryFrame.from_state(
            state,
            check_blocks=False,
        )
    ]

    initial_raw_frames = list(initial_frames)
    retained_loaded_samples = 0

    for inventory_index in range(11):
        inventory_frame = capture_planned_scene(session.game, window, frame)

        inventory_state = analyze(
            perception_engine,
            inventory_frame,
            frame_id=20 + inventory_index,
        )

        raw_inventory = InventoryFrame.from_state(
            inventory_state,
            check_blocks=False,
        )

        initial_raw_frames.append(raw_inventory)

        retained_inventory = retain_loaded_reference(
            reference_image=frame,
            current_image=inventory_frame,
            reference=initial_frames[0],
            observed=raw_inventory,
            reference_sling=(
                state.slingshot.bbox if state.slingshot is not None else None
            ),
            current_sling=(
                inventory_state.slingshot.bbox
                if inventory_state.slingshot is not None
                else None
            ),
        )

        if retained_inventory is not raw_inventory:
            retained_loaded_samples += 1

            print("Loaded bird retained from verified local appearance")

        initial_frames.append(retained_inventory)

        initial_agreement = resolve_spatial_inventory(
            tuple(initial_frames),
            minimum_track_support=(3 if args.expected_birds is None else 2),
        )

        candidate = initial_agreement.observation
        minimum_frames = 8 if args.expected_birds is None else 4

        print(
            f"Initial inventory {len(initial_frames)}: "
            f"reason={initial_agreement.reason} "
            f"support={initial_agreement.support}/{len(initial_frames)} "
            f"queue={initial_agreement.queue_support}"
        )

        if (
            len(initial_frames) >= minimum_frames
            and candidate is not None
            and candidate.loaded_species == state.loaded_bird.species.value
            and (args.expected_birds is None or candidate.birds == args.expected_birds)
        ):
            break

        sleep(0.08)

    inventory_observations = [sample.birds for sample in initial_frames]

    initial_inventory = initial_agreement.observation

    initial_bird_count = (
        initial_inventory.birds
        if initial_inventory is not None
        and initial_inventory.loaded_species == state.loaded_bird.species.value
        else None
    )

    print(f"Initial queue support: {initial_agreement.queue_support}")

    print(f"Inventory observations: {inventory_observations}")
    print(f"Confirmed initial birds: {initial_bird_count}")

    report["initial_inventory_frames"] = [asdict(sample) for sample in initial_frames]

    report["initial_raw_inventory_frames"] = [
        asdict(sample) for sample in initial_raw_frames
    ]

    report["retained_loaded_samples"] = retained_loaded_samples

    print(f"Retained loaded observations: {retained_loaded_samples}")

    report["initial_inventory_consensus"] = asdict(
        initial_agreement,
    )

    save_report()

    if initial_bird_count is None:
        raise RuntimeError(
            f"Initial bird inventory remains uncertain: "
            f"{initial_agreement.reason}; "
            f"support={initial_agreement.support}/{len(initial_frames)}"
        )

    if args.expected_birds is not None and initial_bird_count != args.expected_birds:
        raise RuntimeError(
            f"Inventory continuity mismatch: expected "
            f"{args.expected_birds}, confirmed {initial_bird_count}"
        )

    report["planning_bird_count"] = len(state.birds)
    report["bird_count"] = initial_bird_count
    report["initial_inventory_observations"] = inventory_observations
    report["initial_queue_support"] = initial_agreement.queue_support

    lifecycle = ShotLifecycle(initial_bird_count, initially_loaded=True)
    launch_verifier = LaunchVerifier()
    report["shot_lifecycle"] = asdict(lifecycle.snapshot())
    save_report()

    print("\n========== PRE-LAUNCH VALIDATION ==========")

    capture_planned_scene(session.game, window, frame)

    verify_cursor(mouse, release)
    verify_cursor(mouse, anchor)

    current = capture_planned_scene(session.game, window, frame)

    if retained_loaded_samples:

        def capture_verified():
            return capture_planned_scene(session.game, window, frame)

        current = confirm_loaded_reference(
            frame,
            current,
            initial_frames[0],
            capture_verified,
            lambda image: InventoryFrame.from_state(
                analyze(perception_engine, image, frame_id=60),
                check_blocks=False,
            ),
        )

        if current is None:
            raise RuntimeError("Retained loaded bird appearance changed before launch")

        verify_window(window)

    launch_reference = current.copy()
    loaded_bbox = initial_agreement.loaded_box

    if loaded_bbox is None:
        raise RuntimeError("Confirmed loaded bird box unavailable")
    launch_bbox = (
        int(loaded_bbox.x),
        int(loaded_bbox.y),
        int(loaded_bbox.width),
        int(loaded_bbox.height),
    )
    lifecycle.begin_release(perf_counter())
    report["launch_started"] = True
    report["shot_lifecycle"] = asdict(lifecycle.snapshot())
    save_report()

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
        save_report()

        if selected_ability is not None and activation_intent is not None:
            activation_report = execute_chuck_activation(
                window=window,
                mouse=mouse,
                detector=session.game.detector,
                reference=launch_reference,
                projectile=selected_ability.projectile,
                anchor=anchor,
                camera_scale=canonical.scale,
                intent=activation_intent,
                release=event,
                output=args.output / "ability_flight",
            )

            report["ability_execution"].update(activation_report)

            save_report()

            print(
                "Ability activation input: "
                f"{activation_report['activation_input_sent']}"
            )

            print(f"Ability execution result: {activation_report['reason']}")

    report["executed"] = True
    report["record_flight"] = args.record_flight
    report["strategy_rank"] = args.shot_rank

    save_report()

    print("Bird released; visual confirmation pending")

    launch_evidence = None
    if not args.record_flight:
        try:
            launch_evidence = launch_verifier.verify(
                reference=launch_reference,
                capture=session.game.capture,
                bbox=launch_bbox,
            )
        except (RuntimeError, ValueError, TimeoutError) as error:
            report["launch_evidence_error"] = str(error)
        else:
            report["launch_evidence"] = asdict(launch_evidence)
            print("\n========== LAUNCH EVIDENCE ==========")
            print(f"Loaded region changed: {launch_evidence.changed}")
            print(
                f"Maximum changed fraction: {launch_evidence.maximum_changed_fraction:.2%}"
            )
            print(f"Observation time: {launch_evidence.elapsed_seconds:.3f}s")

    entity_engine = perception_engine.entity_engine
    if entity_engine is not None:
        entity_engine.terrain_segmenter.invalidate()
        entity_engine.recovery.invalidate()

    save_report()

    if not args.record_flight:
        print("Lightweight execution: flight recording disabled")

        elapsed_observation = (
            launch_evidence.elapsed_seconds if launch_evidence is not None else 0.0
        )
        wait_time = max(0.0, max(3.0, shot.flight_time + 2.0) - elapsed_observation)

        print(f"Initial flight observation wait: {wait_time:.3f}s")

        sleep(wait_time)

    print("\n========== POST-SHOT OBSERVATION ==========")

    terminal_capture = TerminalCapture(session.game)

    try:
        settled = session.stabilizer.wait(
            terminal_capture.capture,
            timeout=args.settle_timeout,
        )

        after = settled.frame

        report["settled"] = True

    except TimeoutError:
        after = terminal_capture.capture()

        report["settled"] = False

    save_image(
        args.output / "after.png",
        after,
    )

    press = (report.get("ability_execution") or {}).get("activation_press_interval")

    report["aim_errors"] = aim_errors(
        trail_points(frame, after),
        anchor,
        report["slingshot_scale"],
        candidate_projectile(
            best.candidate,
            nominal_launch_model,
            position_model,
            planner.gravity,
        ),
        until=press[0] if press else None,
    )

    detection = session.game.detector.detect(after)

    report["post_shot_state"] = detection.state.value

    print(f"Game state: {detection.state.value}")

    save_report()

    if not report["settled"]:
        print("Scene unstable; further gameplay blocked")

    else:
        try:
            final_bird = initial_bird_count == 1

            if final_bird:
                print("Final bird released; waiting for terminal outcome")

            outcome = session.wait_for_outcome(
                timeout=args.outcome_timeout,
                transition_seen=(detection.state is GameState.TRANSITION),
                require_terminal=final_bird,
                observe=(terminal_capture.detect_state if final_bird else None),
            )

            report["outcome_state"] = outcome.state.value

            print(f"Resolved outcome: {outcome.state.value}")

            if outcome.state is GameState.PLAYING:
                try:
                    print("Restoring calibrated camera")

                    prepare_post_shot = partial(
                        prepare_calibrated_scene,
                        session,
                        engine_factory,
                        calibration,
                        frame_id=2,
                        timeout=args.prepare_timeout,
                        attempts=args.camera_attempts,
                        auto_scale=args.expected_sling_scale is None,
                        active_perception=active_perception,
                    )

                    recovered, updated = prepare_post_shot()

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

                    print("\n========== INVENTORY RECONCILIATION ==========")

                    samples = []
                    agreement = resolve_spatial_inventory(())
                    observation_frame = None
                    observation_state = None
                    scene_consistent = True
                    refreshes = 0

                    for observation_index in range(POST_SHOT_OBSERVATIONS):
                        observation_frame = capture_matching_scene(
                            session.game,
                            recovered.frame,
                        )

                        if observation_frame is None:
                            refreshed_scene = refresh_settled_scene(
                                session.game,
                                prepare_post_shot,
                                refreshes,
                            )

                            if refreshed_scene is None:
                                scene_consistent = False
                                break

                            recovered, updated = refreshed_scene
                            refreshes += 1
                            samples = []
                            agreement = resolve_spatial_inventory(())
                            continue

                        observation_state = analyze(
                            perception_engine,
                            observation_frame,
                            frame_id=30 + observation_index,
                        )

                        samples.append(
                            InventoryFrame.from_state(
                                observation_state,
                            )
                        )

                        agreement = resolve_spatial_inventory(
                            tuple(samples),
                            require_block_consensus=False,
                            allow_departures=True,
                        )

                        fused = agreement.observation

                        print(
                            f"Inventory observation {observation_index + 1}: "
                            f"raw={samples[-1].birds} "
                            f"fused={fused.birds if fused is not None else None} "
                            f"blocks={samples[-1].blocks} "
                            f"loaded={samples[-1].loaded_species} "
                            f"context agreement={agreement.confidence:.2%} "
                            f"queue support={agreement.queue_support} reason={agreement.reason}"
                        )

                        if fused is not None and fused.birds == initial_bird_count - 1:
                            break

                        sleep(0.08)

                    report["post_shot_refreshes"] = refreshes
                    report["post_shot_inventory_frames"] = [
                        asdict(sample) for sample in samples
                    ]

                    inventory = agreement.observation if scene_consistent else None

                    confirmed_pigs = None
                    pig_source = None

                    if inventory is not None and observation_state is not None:
                        known_boxes = tuple(pig.bbox for pig in updated.pigs)
                        observed_boxes = tuple(
                            pig.bbox for pig in observation_state.pigs
                        )

                        confirmed_pigs = retained_pig_count(
                            recovered.frame,
                            observation_frame,
                            known_boxes,
                            observed_boxes,
                        )

                        if confirmed_pigs is not None:
                            pig_source = "retained"

                        if confirmed_pigs is None:
                            entity_engine = perception_engine.entity_engine

                            if entity_engine is not None:
                                sprite_detector = getattr(
                                    entity_engine.pig_detector,
                                    "sprite_detector",
                                    None,
                                )

                                if sprite_detector is not None:
                                    local_start = perf_counter()

                                    confirmed_pigs = reverify_pig_count(
                                        observation_frame,
                                        known_boxes,
                                        observed_boxes,
                                        sprite_detector,
                                        entity_engine.verifier,
                                    )

                                    print(
                                        f"Local pig verification: "
                                        f"{(perf_counter() - local_start) * 1000:.3f} ms"
                                    )

                                    if confirmed_pigs is not None:
                                        pig_source = "local"

                        if confirmed_pigs is None:
                            print("Refreshing active pig perception once")

                            try:
                                refreshed, refreshed_state = prepare_calibrated_scene(
                                    session,
                                    engine_factory,
                                    calibration,
                                    frame_id=2,
                                    timeout=args.prepare_timeout,
                                    attempts=args.camera_attempts,
                                    auto_scale=args.expected_sling_scale is None,
                                    active_perception=active_perception,
                                )

                                verify_scene(recovered.frame, refreshed.frame)

                                if (
                                    refreshed_state.ready_to_plan
                                    and refreshed_state.pigs
                                ):
                                    confirmed_pigs = len(refreshed_state.pigs)
                                    pig_source = "active_refresh"
                                    updated = refreshed_state
                                    recovered = refreshed

                            except (RuntimeError, TimeoutError) as error:
                                latest = session.game.detect_state()

                                if (
                                    latest.state.terminal
                                    or latest.state is GameState.TRANSITION
                                ):
                                    raise

                                print(f"Pig refresh incomplete: {error}")

                    launch_supported = (
                        inventory is not None
                        and inventory.birds == initial_bird_count - 1
                        and launch_observed(
                            launch_evidence,
                            report.get("ability_execution"),
                        )
                    )

                    report["post_shot_consensus"] = {
                        "inventory_frames": [asdict(sample) for sample in samples],
                        "stable": inventory is not None and confirmed_pigs is not None,
                        "samples": agreement.samples,
                        "confidence": agreement.confidence,
                        "raw_bird_counts": [sample.birds for sample in samples],
                        "queue_support": agreement.queue_support,
                        "inventory": asdict(inventory)
                        if inventory is not None
                        else None,
                        "confirmed_pigs": confirmed_pigs,
                        "pig_source": pig_source,
                    }

                    report["post_shot"]["ready_to_plan"] = (
                        inventory is not None
                        and inventory.loaded
                        and confirmed_pigs is not None
                        and confirmed_pigs > 0
                    )

                    if inventory is not None:
                        report["post_shot"]["birds"] = inventory.birds
                        report["post_shot"]["blocks"] = inventory.blocks

                    report["post_shot"]["pigs"] = confirmed_pigs

                    print(f"Confirmed remaining pigs: {confirmed_pigs}")
                    print(f"Pig verification source: {pig_source}")

                    snapshot = lifecycle.observe(
                        ShotObservation(
                            timestamp=perf_counter(),
                            settled=report["settled"],
                            launch_detected=launch_supported,
                            next_bird_loaded=inventory.loaded
                            if inventory is not None
                            else False,
                            observed_birds=inventory.birds
                            if inventory is not None
                            else None,
                            observed_pigs=confirmed_pigs,
                            observed_blocks=inventory.blocks
                            if inventory is not None
                            else None,
                        )
                    )
                    report["shot_lifecycle"] = asdict(snapshot)
                    print(f"Shot phase: {snapshot.phase.value}")
                    print(f"Launch confirmed: {snapshot.launch_confirmed}")
                    print(f"Expected birds after launch: {initial_bird_count - 1}")
                    print(f"Observed birds: {snapshot.observed_birds}")
                    print(f"Inventory consistent: {snapshot.inventory_consistent}")
                    print(f"Ready for next shot: {snapshot.ready_for_next_shot}")
                    save_report()

                except (RuntimeError, TimeoutError):
                    resolved = resolve_interrupted_outcome(
                        session,
                        terminal_capture.detect_state,
                        args.outcome_timeout,
                    )

                    if resolved is None:
                        raise

                    print("Late terminal outcome detected")

                    outcome = resolved

                    report["outcome_state"] = outcome.state.value

                    print(f"Late outcome: {outcome.state.value}")

                else:
                    latest = session.game.detect_state()

                    if latest.state is GameState.TRANSITION or latest.state.terminal:
                        print("Outcome changed during camera recovery")

                        outcome = session.wait_for_outcome(
                            timeout=args.outcome_timeout,
                            transition_seen=True,
                            observe=terminal_capture.detect_state,
                        )

                        report["outcome_state"] = outcome.state.value

                        print(f"Late outcome: {outcome.state.value}")

            if outcome.state.terminal:
                snapshot = lifecycle.observe(
                    ShotObservation(
                        timestamp=perf_counter(),
                        settled=report["settled"],
                        terminal=True,
                    )
                )
                report["shot_lifecycle"] = asdict(snapshot)
                report["shot_lifecycle"]["terminal"] = True
                report["shot_lifecycle"]["ready_for_next_shot"] = False
                final = terminal_capture.capture()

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
                        terminal_capture.capture,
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
                report["terminal_focus_recovered"] = terminal_capture.refocused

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
