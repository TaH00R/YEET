import argparse
import json
from math import cos, radians, sin
from pathlib import Path
from time import perf_counter_ns, sleep

import cv2
from shoot_at import load_models

from yeet.capture.screen import capture_flight_frame, capture_frame
from yeet.capture.window import (
    focus_game_window,
)
from yeet.control.ability_activation import (
    ActivationDecision,
    ActivationGate,
    ActivationIntent,
    ActivationObservation,
    ActivationPolicyConfig,
)
from yeet.control.chuck_tracking import (
    adaptive_tracking_center,
    locate_chuck,
    screen_prediction,
    yellow_mask,
)
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
)
from yeet.control.coordinates import Point as ControlPoint
from yeet.control.launch_recording import execute_launch
from yeet.control.timed_mouse import TimedMouseController
from yeet.physics.projectile import Projectile
from yeet.vision.motion import analyze_motion, is_stable
from yeet.vision.stability import SceneStabilizer
from yeet.vision.state import GameState, GameStateDetector
from yeet.world.abilities import AbilityState, BirdAbility
from yeet.world.geometry import Point
from yeet.world.state import WorldPhase


def verify_reference(reference, current):
    if reference.shape != current.shape:
        raise RuntimeError("Frame dimensions changed")

    motion = analyze_motion(reference, current)

    print(f"Scene mean difference: {motion.mean_difference:.4f}")
    print(f"Scene changed ratio: {motion.changed_ratio:.4%}")

    if not is_stable(
        motion,
        max_mean_difference=1.0,
        max_changed_ratio=0.01,
    ):
        raise RuntimeError("Scene changed; generate a fresh plan")


def reconstruct_projectile(plan, calibration):
    gravity, launch, position, _, _ = load_models(
        calibration,
    )

    angle = radians(plan["angle"])
    distance = plan["pullback_distance"]

    pullback = Point(
        distance * cos(angle),
        distance * sin(angle),
    )

    return Projectile(
        position.predict(pullback),
        launch.predict(pullback),
        gravity,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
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
        "--standard-rules",
        action="store_true",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists")

    data = json.loads((args.plan / "results.json").read_text())

    plan = data.get("selected")

    if not plan:
        raise RuntimeError("No selected plan")

    if (
        plan["ability"] != "accelerate"
        or not plan["uses_ability"]
        or not plan["productive"]
        or not plan["release_valid"]
        or not plan["activation_allowed_in_model"]
    ):
        raise RuntimeError("No valid Chuck activation recommendation")

    if not args.standard_rules:
        raise RuntimeError("Standard ability rules must be confirmed")

    reference = cv2.imread(str(args.plan / "before.png"))

    if reference is None:
        raise RuntimeError("Plan reference image missing")

    projectile = reconstruct_projectile(
        plan,
        args.calibration,
    )

    anchor = Point(*plan["anchor"])
    release = Point(*plan["release"])

    activation = plan["activation_time"]

    intent = ActivationIntent(
        shot_id="controlled-chuck-0001",
        bird_id=plan["loaded_bird_id"],
        ability=BirdAbility.ACCELERATE,
        activation_time=activation,
        latest_activation_time=(plan["baseline_flight_time"] - 0.03),
    )

    window = focus_game_window()

    sleep(1.0)

    current = (
        SceneStabilizer(
            required_frames=3,
        )
        .wait(
            lambda: capture_frame(window),
            timeout=10.0,
        )
        .frame
    )

    cv2.imwrite(
        str(args.plan / "preflight.png"),
        current,
    )

    verify_reference(reference, current)

    detector = GameStateDetector(
        directory=Path("data/templates"),
    )

    if detector.detect(current).state != GameState.PLAYING:
        raise RuntimeError("Game is not playing")

    x, y, w, h = plan["loaded_bbox"]

    loaded = current[y : y + h, x : x + w]

    if not loaded.size:
        raise RuntimeError("Loaded bird region unavailable")

    if cv2.countNonZero(yellow_mask(loaded)) < 20:
        raise RuntimeError("Loaded Chuck could not be corroborated")

    height, width = current.shape[:2]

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

    anchor_control = ControlPoint(anchor.x, anchor.y)

    release_control = ControlPoint(release.x, release.y)

    tap_position = ControlPoint(
        anchor.x,
        max(150.0, anchor.y - 300.0),
    )

    mapper.device_position(anchor_control)
    mapper.device_position(release_control)
    mapper.device_position(tap_position)

    print("========== CONTROLLED CHUCK SHOT ==========")
    print(f"Anchor: {anchor}")
    print(f"Release: {release}")
    print(f"Activation: {activation:.6f}s")
    print(f"Input scale: {args.scale}")

    if not args.execute:
        print("Preflight checks passed")
        print("Execution disabled; use --execute explicitly")
        return

    args.output.mkdir(parents=True)

    mouse = TimedMouseController(mapper)

    mouse.move(anchor_control)

    sleep(0.2)

    actual = mapper.desktop_to_image(mouse.cursor_position())

    cursor_error = Point(
        actual.x,
        actual.y,
    ).distance_to(anchor)

    print(f"Cursor error: {cursor_error:.3f} px")

    if cursor_error > 5.0:
        raise RuntimeError("Mouse calibration verification failed")

    before = capture_frame(window)

    verify_reference(reference, before)

    if detector.detect(before).state != GameState.PLAYING:
        raise RuntimeError("Game state changed before launch")

    cv2.imwrite(
        str(args.output / "before.png"),
        before,
    )

    event = execute_launch(
        mouse,
        anchor_control,
        release_control,
        delay=0.0,
    )

    print(f"Release latency: {event.duration_ms:.3f} ms")
    print(f"Release uncertainty: {event.uncertainty_ms:.3f} ms")

    mouse.move(tap_position)

    gate = ActivationGate(
        intent,
        event,
        config=ActivationPolicyConfig(
            maximum_observation_age=0.120,
        ),
    )

    samples = []
    flight_frames = []
    activation_press_interval = None
    post_capture_error = None
    previous = None
    previous_expected = None
    tracking_history = []
    activated = False
    activation_error = None
    last_frame = None

    while True:
        start = perf_counter_ns()

        image, captured = capture_flight_frame(window)

        end = perf_counter_ns()

        elapsed = (captured - event.timestamp_ns) / 1e9

        if elapsed < 0:
            continue

        expected = screen_prediction(
            projectile,
            anchor,
            plan["camera_scale"],
            elapsed,
        )

        tracking_center = adaptive_tracking_center(
            tracking_history,
            elapsed,
            expected,
        )

        located = locate_chuck(
            before,
            image,
            tracking_center,
        )

        flight_confirmed = False

        if located is not None:
            motion_consistent = previous is None

            if previous is not None and previous_expected is not None:
                dx = located.x - previous.x
                dy = located.y - previous.y

                expected_dx = expected.x - previous_expected.x
                expected_dy = expected.y - previous_expected.y

                motion_consistent = (
                    expected_dx > 0
                    and dx > 5
                    and dx >= expected_dx * 0.35
                    and dx <= expected_dx * 1.8 + 10
                    and abs(dy - expected_dy) <= 25
                )

                flight_confirmed = motion_consistent and located.x > anchor.x + 20

            if not motion_consistent:
                tracking_history.clear()

            tracking_history.append((elapsed, located.x, located.y))

            tracking_history = tracking_history[-4:]

            previous = located
            previous_expected = expected

        else:
            previous = None
            previous_expected = None
            tracking_history.clear()

        game_state = detector.detect(image).state

        observation = ActivationObservation(
            shot_id=intent.shot_id,
            bird_id=(intent.bird_id if located is not None else None),
            captured_ns=captured,
            phase=(
                WorldPhase.PLAYING
                if game_state == GameState.PLAYING
                else WorldPhase.UNKNOWN
            ),
            ability_state=(
                AbilityState.READY if flight_confirmed else AbilityState.UNKNOWN
            ),
            focused=True,
            flight_confirmed=flight_confirmed,
            impact_detected=False,
        )

        now = perf_counter_ns()

        remaining = activation - (now - event.timestamp_ns) / 1e9

        observation_age = (now - captured) / 1e9

        available_wait = gate.config.maximum_observation_age - observation_age - 0.005

        if (
            flight_confirmed
            and game_state == GameState.PLAYING
            and 0 < remaining <= available_wait
        ):
            sleep(remaining)

        decision = gate.poll(
            perf_counter_ns(),
            observation,
        )

        samples.append(
            {
                "elapsed": elapsed,
                "capture_ms": (end - start) / 1e6,
                "expected": list(expected.as_tuple()),
                "tracking_center": list(tracking_center.as_tuple()),
                "adaptive_tracking": tracking_center != expected,
                "local_tracking_error_px": (
                    located.distance_to(tracking_center)
                    if located is not None
                    else None
                ),
                "observed": (list(located.as_tuple()) if located is not None else None),
                "flight_confirmed": flight_confirmed,
                "observation_age_ms": ((perf_counter_ns() - captured) / 1e6),
                "tracking_error_px": (
                    located.distance_to(expected) if located is not None else None
                ),
                "decision": decision.decision.value,
                "reason": decision.reason,
            }
        )

        last_frame = image
        flight_frames.append(("pre", elapsed, image))

        if decision.decision == ActivationDecision.WOULD_ACTIVATE:
            deadline_seconds = (
                min(
                    intent.latest_activation_time,
                    activation + gate.config.timing_tolerance,
                )
                - event.uncertainty_ms / 1000
            )

            deadline_ns = min(
                event.timestamp_ns + round(deadline_seconds * 1e9),
                captured + round(gate.config.maximum_observation_age * 1e9),
            )

            press_interval = mouse.press_before(deadline_ns)

            if press_interval is None:
                print("Activation cancelled: final input deadline missed")
                break

            press_started, press_completed = press_interval

            activation_error = (
                (press_started - event.timestamp_ns) / 1e9 - activation
            ) * 1000

            activation_press_interval = [
                (press_started - event.timestamp_ns) / 1e9,
                (press_completed - event.timestamp_ns) / 1e9,
            ]

            try:
                sleep(0.02)
            finally:
                mouse.release()

            activated = True

            post_deadline = perf_counter_ns() + 450_000_000

            while perf_counter_ns() < post_deadline:
                try:
                    post_image, post_captured = capture_flight_frame(window)
                except RuntimeError as error:
                    post_capture_error = str(error)
                    break

                post_elapsed = (post_captured - event.timestamp_ns) / 1e9

                flight_frames.append(("post", post_elapsed, post_image))

            print(
                f"Activation input sent: {activation_error:+.3f} ms from planned time"
            )

            break

        if decision.decision == ActivationDecision.CANCELLED:
            print(f"Activation cancelled: {decision.reason}")
            break

    if last_frame is not None:
        cv2.imwrite(
            str(args.output / "activation_frame.png"),
            last_frame,
        )

    sleep(2.0)

    settled = False

    try:
        stability = SceneStabilizer(
            required_frames=3,
        ).wait(
            lambda: capture_frame(window),
            timeout=15.0,
        )

        after = stability.frame
        settled = True

    except TimeoutError:
        after = capture_frame(window)

    cv2.imwrite(
        str(args.output / "after.png"),
        after,
    )

    frame_directory = args.output / "flight_frames"
    frame_directory.mkdir(exist_ok=True)

    manifest = []

    for index, (stage, timestamp, frame) in enumerate(flight_frames):
        name = f"{index:03d}_{stage}.png"

        if not cv2.imwrite(
            str(frame_directory / name),
            frame,
        ):
            raise OSError(f"Unable to save flight frame: {name}")

        manifest.append(
            {
                "file": name,
                "stage": stage,
                "elapsed": timestamp,
            }
        )

    (frame_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    report = {
        "activation_press_interval": activation_press_interval,
        "recorded_flight_frames": len(manifest),
        "post_activation_frames": sum(row["stage"] == "post" for row in manifest),
        "post_capture_error": post_capture_error,
        "shot_released": True,
        "activation_input_sent": activated,
        "activation_effect_verified": False,
        "activation_error_ms": activation_error,
        "release_latency_ms": event.duration_ms,
        "release_uncertainty_ms": event.uncertainty_ms,
        "settled": settled,
        "game_state": detector.detect(after).state.value,
        "tracking_samples": samples,
    }

    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    print("\n========== CONTROLLED SHOT RESULT ==========")
    print(f"Activation input sent: {activated}")
    print(f"Tracking samples: {len(samples)}")
    print(f"Settled: {settled}")
    print(f"Game state: {report['game_state']}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
