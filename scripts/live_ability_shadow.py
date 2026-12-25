import argparse
import json
import subprocess
import tempfile
from math import cos, isfinite, radians, sin
from pathlib import Path
from time import monotonic, perf_counter, sleep

import cv2
from evaluate_hybrid_proposals import evaluate_frame
from live_routed_shadow import infer, receive
from loaded_chuck_reference import recover_loaded_chuck
from shoot_at import load_models

from yeet.capture.screen import capture_frame
from yeet.capture.window import (
    find_game_window,
    focus_game_window,
    is_game_focused,
)
from yeet.planning.ability_world_exploration import (
    plan_world_exploratory,
)
from yeet.planning.world_planner import WorldPlanner
from yeet.vision.detectors.species_router import route_species
from yeet.vision.motion import analyze_motion, is_stable
from yeet.vision.production import create_production_perception
from yeet.vision.routed_world import apply_routed_observations
from yeet.vision.state import GameState, GameStateDetector
from yeet.world.abilities import BirdSpecies
from yeet.world.geometry import Point
from yeet.world.state import WorldPhase
from yeet.world.view_transform import normalize_world


def same_scene(previous, current):
    if previous is None:
        return False

    if not previous.ready_to_plan or not current.ready_to_plan:
        return False

    first = previous.loaded_bird
    second = current.loaded_bird

    previous_sling = previous.slingshot
    current_sling = current.slingshot

    if first is None or second is None:
        return False

    if previous_sling is None or current_sling is None:
        return False

    return (
        previous.frame_size == current.frame_size
        and first.species == second.species
        and first.center.distance_to(second.center) <= 8.0
        and previous_sling.anchor.distance_to(current_sling.anchor) <= 3.0
        and abs(previous_sling.scale / current_sling.scale - 1.0) <= 0.015
        and previous.pig_count == current.pig_count
    )


def screen_position(state, position):
    sling = state.slingshot

    if sling is None:
        raise ValueError("Missing slingshot")

    return (
        round(sling.anchor.x + position.x * sling.scale),
        round(sling.anchor.y - position.y * sling.scale),
    )


def save_preview(image, state, launch, release, output):
    preview = image.copy()

    for pig in state.pigs:
        bbox = pig.bbox

        cv2.rectangle(
            preview,
            (bbox.x, bbox.y),
            (bbox.right, bbox.bottom),
            (0, 255, 0),
            2,
        )

    if state.loaded_bird is not None:
        bbox = state.loaded_bird.bbox

        cv2.rectangle(
            preview,
            (bbox.x, bbox.y),
            (bbox.right, bbox.bottom),
            (255, 255, 0),
            2,
        )

    anchor = screen_position(
        state,
        Point(0, 0),
    )

    cv2.line(
        preview,
        anchor,
        (round(release.x), round(release.y)),
        (255, 0, 255),
        2,
    )

    evaluation = launch.best.evaluation
    prediction = evaluation.prediction

    activation = prediction.activation_time

    duration = activation if evaluation.activation_reached else evaluation.flight_time

    previous = None

    for index in range(101):
        time = duration * index / 100

        position = prediction.initial.position_at(time)

        current = screen_position(state, position)

        if previous is not None:
            cv2.line(
                preview,
                previous,
                current,
                (0, 255, 255),
                2,
            )

        previous = current

    if activation is not None and evaluation.activation_reached:
        center = screen_position(
            state,
            prediction.initial.position_at(activation),
        )

        cv2.circle(
            preview,
            center,
            9,
            (0, 165, 255),
            3,
        )

        cv2.putText(
            preview,
            f"ACTIVATE {activation:.3f}s",
            (center[0] + 12, center[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 165, 255),
            2,
        )

    for impact in evaluation.impacts:
        center = screen_position(
            state,
            impact.collision.position,
        )

        cv2.circle(
            preview,
            center,
            7,
            (0, 0, 255),
            2,
        )

    for effect in evaluation.effects:
        center = screen_position(state, effect.center)

        effect_radius = round(effect.radius * state.slingshot.scale)

        cv2.circle(
            preview,
            center,
            effect_radius,
            (255, 0, 255),
            2,
        )

    if not cv2.imwrite(str(output), preview):
        raise OSError("Unable to save preview")


def plan_frame(planner, state, screen_ground):
    canonical = normalize_world(
        state,
        screen_ground,
    )

    started = perf_counter()

    result = plan_world_exploratory(
        planner,
        canonical.state,
        ground_y=canonical.ground_y,
    )

    elapsed = (perf_counter() - started) * 1000

    best = result.exploration.best

    report = {
        "planning_ms": elapsed,
        "camera_scale": canonical.scale,
        "screen_ground": screen_ground,
        "canonical_ground": canonical.ground_y,
        "ability": result.world.ability.value,
        "activation_allowed_in_model": result.world.activation_allowed,
        "shortlisted_launches": (result.world.abilities.evaluated_launches),
        "explored_launches": len(result.exploration.explored),
        "predictions": (result.exploration.combined.evaluated_predictions),
        "execution_authorized": False,
    }

    if best is None:
        report["status"] = "no_candidate"

        return report, None, None

    candidate = best.candidate

    angle = radians(candidate.pullback_angle)

    distance = canonical.screen_pullback(candidate.pullback_distance)

    anchor = state.slingshot.anchor

    release = Point(
        anchor.x - distance * cos(angle),
        anchor.y + distance * sin(angle),
    )

    release_valid = state.frame_size.contains(release)

    report.update(
        {
            "status": "planned",
            "productive": best.best.productive,
            "source": result.exploration.best_source,
            "ability_exclusive": (result.exploration.ability_exclusive),
            "pullback_distance": candidate.pullback_distance,
            "screen_pullback": distance,
            "angle": candidate.pullback_angle,
            "projectile_mass": candidate.projectile_mass,
            "anchor": list(anchor.as_tuple()),
            "release": list(release.as_tuple()),
            "release_valid": release_valid,
            "activation_time": best.activation_time,
            "baseline_flight_time": (best.search.baseline.evaluation.flight_time),
            "loaded_bird_id": state.loaded_bird.id,
            "loaded_bbox": list(state.loaded_bird.bbox.as_tuple()),
            "uses_ability": best.search.uses_ability,
            "utility": best.score,
            "direct_reward": best.best.evaluation.reward,
            "area_score": best.best.area_score,
            "predicted_eliminations": sorted(best.best.evaluation.eliminated_pigs),
            "predicted_destroyed_blocks": sorted(best.best.evaluation.destroyed_blocks),
        }
    )

    return report, best, release


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/center_detector/day12_adapted_v2/adapted.pt"),
    )

    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/calibration"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detection/live_ability/v1"),
    )

    parser.add_argument(
        "--expected-bird",
        choices=[species.value for species in BirdSpecies],
        required=True,
    )

    parser.add_argument(
        "--standard-rules",
        action="store_true",
    )

    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--ground-y", type=float)

    parser.add_argument(
        "--loaded-reference",
        type=Path,
    )

    args = parser.parse_args()

    if args.frames < 2 or not isfinite(args.interval) or args.interval < 0:
        parser.error("Invalid capture configuration")

    if args.output.exists():
        parser.error("Output directory already exists")

    args.output.mkdir(parents=True)

    reference_image = None
    reference_plan = None

    if args.loaded_reference is not None:
        if args.expected_bird != "chuck" or not args.standard_rules:
            parser.error("Loaded reference recovery requires standard Chuck")

        reference_data = json.loads(
            (args.loaded_reference / "results.json").read_text()
        )

        reference_plan = reference_data.get("selected")

        reference_image = cv2.imread(str(args.loaded_reference / "before.png"))

        if reference_plan is None or reference_image is None:
            raise RuntimeError("Invalid loaded-bird reference")

    templates = Path("data/templates")

    gravity, launch, position, rmse, domain = load_models(
        args.calibration,
    )

    planner = WorldPlanner(
        launch_model=launch,
        position_model=position,
        gravity=gravity,
        domain=domain,
    )

    detector = GameStateDetector(directory=templates)

    engine = create_production_perception(
        templates=templates,
        sprites=Path("data/assets/game_sprites"),
        refined=True,
        include_blocks=True,
    )

    worker = subprocess.Popen(
        [
            "data/ml-env/bin/python",
            "-u",
            "scripts/learned_perception_worker.py",
            str(args.checkpoint),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    results = []
    selected = None
    previous_image = None
    previous_state = None

    try:
        ready = receive(worker, timeout=60.0)

        print("========== LIVE ABILITY PLANNING ==========")
        print(f"Device: {ready['device']}")
        print(f"Gravity: {gravity:.6f}")
        print(f"Position RMSE: {rmse:.3f} px")
        print(f"Expected bird: {args.expected_bird}")
        print(f"Standard rules: {args.standard_rules}")
        print("Execution policy: SHADOW ONLY")

        window = focus_game_window()

        sleep(1.0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.ppm"

            for index in range(1, args.frames + 1):
                started = perf_counter()

                if not is_game_focused(window) or find_game_window() != window:
                    raise RuntimeError("Game window changed")

                image = capture_frame(window)

                timestamp = monotonic()

                game = detector.detect(image)

                if game.state != GameState.PLAYING:
                    print(f"[{index:02d}] Game state: {game.state.value}")

                    previous_state = None
                    previous_image = None

                    sleep(args.interval)
                    continue

                stable = False

                if previous_image is not None and previous_image.shape == image.shape:
                    stable = is_stable(
                        analyze_motion(previous_image, image),
                        max_mean_difference=1.0,
                        max_changed_ratio=0.01,
                    )

                previous_image = image.copy()

                if not cv2.imwrite(str(path), image):
                    raise OSError("Unable to encode frame")

                neural_started = perf_counter()

                learned = infer(worker, path)

                neural_ms = (perf_counter() - neural_started) * 1000

                hybrid = evaluate_frame(
                    engine,
                    image,
                    learned,
                )

                if hybrid is None:
                    previous_state = None

                    print(f"[{index:02d}] Slingshot unavailable")

                    sleep(args.interval)
                    continue

                entities = route_species(
                    learned["entities"],
                    hybrid["hybrid"],
                )

                baseline = engine.analyze(
                    image,
                    frame_id=index,
                    timestamp=timestamp,
                    phase=WorldPhase.PLAYING,
                    standard_rules=args.standard_rules,
                )

                state = apply_routed_observations(
                    baseline,
                    entities,
                    settled=stable,
                    standard_rules=args.standard_rules,
                )

                reference_iou = None

                if (
                    stable
                    and reference_image is not None
                    and reference_plan is not None
                ):
                    state, reference_iou = recover_loaded_chuck(
                        state,
                        image,
                        reference_image,
                        reference_plan,
                    )

                if reference_iou is not None:
                    print(
                        f"[{index:02d}] Loaded reference recovery: "
                        f"IoU={reference_iou:.3f}"
                    )

                loaded = state.loaded_bird

                species = loaded.species.value if loaded is not None else None

                consensus = (
                    stable
                    and same_scene(previous_state, state)
                    and species == args.expected_bird
                )

                previous_state = state

                row = {
                    "frame": index,
                    "stable": stable,
                    "consensus": consensus,
                    "reference_iou": reference_iou,
                    "loaded": species,
                    "birds": state.bird_count,
                    "pigs": state.pig_count,
                    "blocks": state.block_count,
                    "ready": state.ready_to_plan,
                    "neural_ms": neural_ms,
                    "perception_ms": (perf_counter() - started) * 1000,
                    "execution_authorized": False,
                }

                results.append(row)

                print(
                    f"[{index:02d}] "
                    f"loaded={species} "
                    f"pigs={state.pig_count} "
                    f"blocks={state.block_count} "
                    f"stable={stable} "
                    f"consensus={consensus} "
                    f"perception={row['perception_ms']:.2f}ms",
                    flush=True,
                )

                if not consensus:
                    sleep(args.interval)
                    continue

                ground = args.ground_y

                if ground is None:
                    ground = float(
                        min(
                            state.slingshot.bbox.bottom,
                            state.frame_size.height - 1,
                        )
                    )

                report, best, release = plan_frame(
                    planner,
                    state,
                    ground,
                )

                report["ground_source"] = (
                    "provided" if args.ground_y is not None else "slingshot_estimate"
                )

                row["planning"] = report

                print("\n========== LIVE PLAN ==========")
                print(json.dumps(report, indent=2))

                if best is not None:
                    selected = report

                    if not cv2.imwrite(
                        str(args.output / "before.png"),
                        image,
                    ):
                        raise OSError("Unable to save frame")

                    save_preview(
                        image,
                        state,
                        best,
                        release,
                        args.output / "preview.png",
                    )

                    break

                sleep(args.interval)

    finally:
        worker.terminate()

        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()

        if worker.stdin is not None:
            worker.stdin.close()

        if worker.stdout is not None:
            worker.stdout.close()

        (args.output / "results.json").write_text(
            json.dumps(
                {
                    "frames": results,
                    "selected": selected,
                    "execution_authorized": False,
                },
                indent=2,
            )
            + "\n"
        )

    print("\n========== COMPLETE ==========")
    print(f"Frames analyzed: {len(results)}")
    print(f"Plan produced: {selected is not None}")
    print(f"Output: {args.output}")
    print("Execution policy: SHADOW ONLY")

    if selected is None:
        raise SystemExit(2)



if __name__ == "__main__":
    main()
