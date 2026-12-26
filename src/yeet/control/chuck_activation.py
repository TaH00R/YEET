import json
import subprocess
from threading import Event, Lock, Thread
from time import perf_counter_ns, sleep

import cv2

from yeet.capture.screen import capture_flight_frame
from yeet.control.ability_activation import (
    ActivationDecision,
    ActivationGate,
    ActivationObservation,
    ActivationPolicyConfig,
)
from yeet.control.ability_effects import verify_dash_effect, verify_split_effect
from yeet.control.chuck_tracking import (
    adaptive_tracking_center,
    locate_ability,
    screen_prediction,
)
from yeet.control.coordinates import Point
from yeet.vision.state import GameState
from yeet.world.abilities import AbilityState
from yeet.world.state import WorldPhase


def execute_chuck_activation(
    *,
    window,
    mouse,
    detector,
    reference,
    projectile,
    anchor,
    camera_scale,
    intent,
    release,
    output,
):
    config = ActivationPolicyConfig(
        maximum_observation_age=0.120,
        allow_early_activation=True,
    )

    gate = ActivationGate(
        intent,
        release,
        config=config,
    )

    target_ns = release.timestamp_ns + round(intent.activation_time * 1e9)

    deadline_ns = release.timestamp_ns + round(
        (
            min(
                intent.latest_activation_time,
                intent.activation_time + config.timing_tolerance,
            )
            - release.uncertainty_ms / 1000
        )
        * 1e9
    )

    earliest_ns = release.timestamp_ns + round(
        max(
            0.0,
            intent.activation_time
            - config.timing_tolerance
            + release.uncertainty_ms / 1000,
        )
        * 1e9
    )

    stop = Event()
    done = Event()
    lock = Lock()

    samples = []
    frames = []

    latest = None
    tracker_error = None
    press_interval = None
    sent = False
    reason = "activation_window_expired"

    def track():
        nonlocal latest, tracker_error

        history = []
        previous = None
        previous_expected = None

        try:
            while not stop.is_set():
                image, captured = capture_flight_frame(window)

                elapsed = (captured - release.timestamp_ns) / 1e9

                expected = screen_prediction(
                    projectile,
                    anchor,
                    camera_scale,
                    elapsed,
                )

                center = adaptive_tracking_center(
                    history,
                    elapsed,
                    expected,
                )

                located = locate_ability(
                    reference, image, center, ability=intent.ability
                )

                confirmed = False

                if located is not None:
                    consistent = previous is None

                    if previous is not None and previous_expected is not None:
                        dx = located.x - previous.x
                        dy = located.y - previous.y

                        expected_dx = expected.x - previous_expected.x

                        expected_dy = expected.y - previous_expected.y

                        consistent = (
                            expected_dx > 0
                            and dx > 5
                            and dx >= expected_dx * 0.35
                            and dx <= expected_dx * 1.8 + 10
                            and abs(dy - expected_dy) <= 25
                        )

                    if not consistent:
                        history.clear()

                    history.append((elapsed, located.x, located.y))

                    history = history[-4:]

                    confirmed = (
                        consistent
                        and len(history) >= 3
                        and located.x > anchor.x + 20
                        and located.distance_to(center) <= 12
                    )

                    previous = located
                    previous_expected = expected

                else:
                    history.clear()
                    previous = None
                    previous_expected = None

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
                        AbilityState.READY if confirmed else AbilityState.UNKNOWN
                    ),
                    focused=True,
                    flight_confirmed=confirmed,
                )

                sample = {
                    "elapsed": elapsed,
                    "expected": list(expected.as_tuple()),
                    "tracking_center": list(center.as_tuple()),
                    "observed": (
                        list(located.as_tuple()) if located is not None else None
                    ),
                    "flight_confirmed": confirmed,
                    "processing_age_ms": (perf_counter_ns() - captured) / 1e6,
                }

                frames.append((captured, image))
                samples.append(sample)

                with lock:
                    latest = observation

        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.SubprocessError,
            cv2.error,
        ) as error:
            tracker_error = str(error)

        finally:
            done.set()

    tap_position = Point(
        anchor.x,
        max(150.0, anchor.y - 300.0),
    )

    thread = Thread(
        target=track,
        name="yeet-flight-tracker",
        daemon=True,
    )

    started = False

    try:
        mouse.move(tap_position)

        thread.start()
        started = True

        while perf_counter_ns() <= deadline_ns:
            now = perf_counter_ns()

            if done.is_set():
                reason = "tracker_stopped"
                break

            if now < earliest_ns:
                sleep(
                    min(
                        0.002,
                        (earliest_ns - now) / 1e9,
                    )
                )
                continue

            with lock:
                observation = latest

            if observation is None:
                sleep(0.002)
                continue

            decision = gate.poll(
                perf_counter_ns(),
                observation,
            )

            reason = decision.reason

            if decision.decision == ActivationDecision.CANCELLED:
                break

            if decision.decision != ActivationDecision.WOULD_ACTIVATE:
                sleep(0.002)
                continue

            input_deadline = min(
                deadline_ns,
                observation.captured_ns + round(config.maximum_observation_age * 1e9),
            )

            press_interval = mouse.press_before(input_deadline)

            if press_interval is None:
                reason = "input_deadline_missed"
                break

            sent = True
            reason = "activation_input_sent"

            try:
                sleep(0.02)
            finally:
                mouse.release()

            sleep(0.45)
            break

    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        reason = str(error)

    finally:
        stop.set()

        if started:
            thread.join(timeout=5)

            if thread.is_alive():
                raise RuntimeError("Flight tracker failed to terminate")

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = []

    for index, (captured, image) in enumerate(frames):
        name = f"{index:03d}.png"

        saved = cv2.imwrite(
            str(output / name),
            image,
        )

        if not saved:
            continue

        manifest.append(
            {
                "file": name,
                "elapsed": (captured - release.timestamp_ns) / 1e9,
                "stage": (
                    "post"
                    if press_interval is not None and captured >= press_interval[1]
                    else "pre"
                ),
            }
        )

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    evidence = {
        "verified": False,
        "reason": "effect_verification_unavailable",
    }

    if sent:
        interval = [(value - release.timestamp_ns) / 1e9 for value in press_interval]

        if intent.ability.value == "split":
            evidence = verify_split_effect(
                [image for _, image in frames],
                samples,
                camera_scale,
                interval,
            )
        elif intent.ability.value == "accelerate":
            evidence = verify_dash_effect(samples, interval)

    return {
        "activation_input_sent": sent,
        "activation_effect_verified": evidence["verified"],
        "ability_effect_evidence": evidence,
        "activation_timing_verified": (
            press_interval is not None
            and press_interval[0] >= earliest_ns
            and press_interval[1] <= deadline_ns
        ),
        "activation_window_ms": ((deadline_ns - earliest_ns) / 1e6),
        "reason": reason,
        "tracker_error": tracker_error,
        "activation_error_ms": (
            (press_interval[0] - target_ns) / 1e6
            if press_interval is not None
            else None
        ),
        "activation_press_interval": (
            [(value - release.timestamp_ns) / 1e9 for value in press_interval]
            if press_interval is not None
            else None
        ),
        "tracking_samples": samples,
        "recorded_frames": len(manifest),
        "post_activation_frames": sum(row["stage"] == "post" for row in manifest),
    }


def launch_observed(launch_evidence, ability_execution):
    if launch_evidence is not None and launch_evidence.changed:
        return True

    return (
        ability_execution is not None
        and ability_execution.get("activation_input_sent") is True
    )
