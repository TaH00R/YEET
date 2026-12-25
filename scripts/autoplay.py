import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from play_level import create_session

from yeet.control.attempts import (
    AttemptDecision,
    first_shot_parameters,
)
from yeet.control.mastery import (
    positive_count,
    same_opening,
    summarize_campaign,
    validate_opening,
    worker_decision,
)
from yeet.control.navigation import LevelNavigator
from yeet.planning.experience import extract_experiences
from yeet.vision.outcome import OutcomeAction, OutcomeEvaluator
from yeet.vision.result_completion import ResultCompletionDetector
from yeet.vision.score import ScoreRecognizer
from yeet.vision.stars import StarRecognizer
from yeet.vision.state import GameState


class AutonomousAgent:
    def __init__(self, args):
        self.args = args
        self.seed_attempts = []
        self.seed_scene = None

        for history_path in args.seed_history:
            previous = json.loads(history_path.read_text(encoding="utf-8"))

            if previous.get("schema_version") != 1:
                raise ValueError("Unsupported history version")

            levels = previous.get("levels", [])

            if len(levels) != 1:
                raise ValueError("Seed history must describe exactly one level")

            scene = levels[0].get("opening_scene")

            if scene is None:
                if not args.allow_unverified_seed:
                    raise ValueError("Legacy seed requires --allow-unverified-seed")

                print("Warning: importing manually verified legacy history")

            else:
                if self.seed_scene is not None and not same_opening(
                    self.seed_scene, scene
                ):
                    raise ValueError("Seed histories describe different levels")

                self.seed_scene = scene

            self.seed_attempts.extend(levels[0]["attempts"])

        print(f"Imported attempts: {len(self.seed_attempts)}")

        self.root = args.output

        self.root.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.history = {
            "schema_version": 1,
            "seed_history": [str(path) for path in args.seed_history],
            "status": "running",
            "requested_levels": args.levels,
            "max_attempts": args.max_attempts,
            "max_shots": args.max_shots,
            "levels": [],
        }

        self.started = perf_counter()

        self.save_history()

    def save_history(self):
        self.history["elapsed_seconds"] = perf_counter() - self.started
        self.history["metrics"] = summarize_campaign(self.history)

        temporary = self.root / "history.tmp"
        destination = self.root / "history.json"

        temporary.write_text(
            json.dumps(self.history, indent=2),
            encoding="utf-8",
        )

        temporary.replace(destination)

    def run_shot(
        self,
        level_index,
        attempt_index,
        shot_index,
        excluded,
        experiences=(),
        expected_birds=None,
        opening_guard=None,
    ):
        output = (
            self.root
            / f"level_{level_index:03d}"
            / f"attempt_{attempt_index:03d}"
            / f"shot_{shot_index:03d}"
        )

        command = [
            sys.executable,
            str(Path(__file__).with_name("play_level.py")),
            "--output",
            str(output),
            "--execute",
            "--templates",
            str(self.args.templates),
            "--calibration",
            str(self.args.calibration),
            "--digit-templates",
            str(self.args.digit_templates),
            "--scale",
            *map(str, self.args.scale),
            "--offset",
            *map(str, self.args.offset),
        ]

        if self.args.expected_sling_scale is not None:
            command.extend(
                [
                    "--expected-sling-scale",
                    str(self.args.expected_sling_scale),
                ]
            )

        if (
            self.args.expected_anchor is not None
            and level_index == 1
            and (shot_index == 1 or self.args.expected_sling_scale is not None)
        ):
            command.extend(
                [
                    "--expected-anchor",
                    *map(str, self.args.expected_anchor),
                ]
            )

        if experiences:
            output.parent.mkdir(parents=True, exist_ok=True)

            experience_path = output.parent / "experience.json"

            experience_path.write_text(
                json.dumps(
                    [asdict(item) for item in experiences],
                    indent=2,
                ),
                encoding="utf-8",
            )

            command.extend(["--experience", str(experience_path)])

        if opening_guard is not None:
            output.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            guard_path = output.parent / "opening_guard.json"

            guard_path.write_text(
                json.dumps(opening_guard, indent=2),
            )

            command.extend(
                [
                    "--opening-guard",
                    str(guard_path),
                ]
            )

        if expected_birds is not None:
            command.extend(["--expected-birds", str(expected_birds)])

        command.extend(["--expected-size", *map(str, self.args.expected_size)])

        if self.args.record_flight:
            command.append("--record-flight")

        for distance, angle in excluded:
            command.extend(
                [
                    "--exclude-shot",
                    str(distance),
                    str(angle),
                ]
            )

        print(
            f"\n========== LEVEL {level_index} | "
            f"ATTEMPT {attempt_index} | "
            f"SHOT {shot_index} ==========",
            flush=True,
        )

        started = perf_counter()
        completed = subprocess.run(
            command,
            check=False,
        )

        path = output / "report.json"

        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
        else:
            report = {}

        report["worker_seconds"] = perf_counter() - started
        report["worker_exit_code"] = completed.returncode
        report["output"] = str(output)

        if completed.returncode != 0:
            report["worker_error"] = True

        return report

    def navigate(self, report, action):
        result = report["level_result"]

        _, _, session = create_session(self.args)

        navigator = LevelNavigator(
            session.game,
            self.args.templates,
        )

        evaluator = OutcomeEvaluator(
            detector=session.game.detector,
            completion=ResultCompletionDetector(
                self.args.templates / "result_best.png"
            ),
            stars=StarRecognizer(),
            score=ScoreRecognizer.from_directory(self.args.digit_templates),
        )

        state = GameState(result["state"])

        frame = session.game.capture()

        current = evaluator.evaluate(
            frame,
            stabilized=(state is GameState.VICTORY and result["complete"]),
        )

        if current.state is not state:
            raise RuntimeError("Terminal state changed")

        if current.action is not action:
            raise RuntimeError("Navigation decision changed")

        if current.stars != result["stars"]:
            raise RuntimeError("Star count changed before navigation")

        if not current.complete:
            raise RuntimeError("Outcome is no longer complete")

        navigator.navigate(
            action,
            expected_state=state,
            mastered=current.mastered,
        )

    def run_attempt(
        self,
        level_index,
        attempt_index,
        level,
    ):
        previous_attempts = (self.seed_attempts if level_index == 1 else []) + level[
            "attempts"
        ]

        excluded = first_shot_parameters(previous_attempts)
        experiences = extract_experiences(previous_attempts)

        print(f"Learned experiences: {len(experiences)}")
        print(f"Excluded opening shots: {len(excluded)}")

        attempt = {
            "index": attempt_index,
            "excluded_opening_shots": excluded,
            "shots": [],
            "result": None,
            "status": "running",
        }

        level["attempts"].append(attempt)

        self.save_history()

        expected_birds = level.get("initial_birds")

        guard = {
            "same": level.get("opening_scene")
            or (self.seed_scene if level_index == 1 else None),
            "different": (
                self.history["levels"][-2].get("opening_scene")
                if level_index > 1
                else None
            ),
        }

        for shot_index in range(
            1,
            self.args.max_shots + 1,
        ):
            report = self.run_shot(
                level_index,
                attempt_index,
                shot_index,
                excluded if shot_index == 1 else (),
                experiences if shot_index == 1 else (),
                expected_birds=expected_birds,
                opening_guard=guard if shot_index == 1 else None,
            )

            attempt["shots"].append(report)

            if shot_index == 1 and not report.get("worker_error"):
                scene = report.get("opening_scene")

                if scene is None:
                    report["recovery_error"] = "Missing opening scene"

                else:
                    try:
                        validate_opening(scene, guard)

                    except RuntimeError as error:
                        report["recovery_error"] = str(error)

                    else:
                        if report.get("executed") is True:
                            if level.get("opening_scene") is None:
                                level["opening_scene"] = scene

                            if level.get("initial_birds") is None and positive_count(
                                report.get("bird_count")
                            ):
                                level["initial_birds"] = report["bird_count"]

            decision, remaining = worker_decision(
                report,
                expected_birds,
            )

            if decision is AttemptDecision.SHOOT:
                expected_birds = remaining
                print(f"Next shot inventory: {expected_birds}")

            elif decision is AttemptDecision.STOP:
                print("Worker or lifecycle validation failed; stopping attempt")

            attempt["decision"] = decision.value

            self.save_history()

            if decision is AttemptDecision.SHOOT:
                continue

            attempt["result"] = (
                report.get("level_result")
                if decision
                in (
                    AttemptDecision.RETRY,
                    AttemptDecision.MASTERED,
                )
                else None
            )
            attempt["status"] = decision.value

            self.save_history()

            return decision, report

        attempt["status"] = "shot_budget_exhausted"

        self.save_history()

        return AttemptDecision.STOP, None

    def run_level(self, level_index):
        level = {
            "index": level_index,
            "status": "running",
            "attempts": [],
            "best_score": None,
            "best_stars": 0,
            "opening_scene": None,
            "initial_birds": None,
        }

        self.history["levels"].append(level)

        self.save_history()

        for attempt_index in range(
            1,
            self.args.max_attempts + 1,
        ):
            decision, report = self.run_attempt(
                level_index,
                attempt_index,
                level,
            )

            result = report.get("level_result") if report is not None else None

            if (
                result
                and result.get("complete")
                and decision
                in (
                    AttemptDecision.RETRY,
                    AttemptDecision.MASTERED,
                )
            ):
                stars = result.get("stars")
                score = result.get("score")

                if stars is not None:
                    level["best_stars"] = max(
                        level["best_stars"],
                        stars,
                    )

                if score is not None:
                    previous = level["best_score"]

                    if previous is None or score > previous:
                        level["best_score"] = score

            self.save_history()

            if decision is AttemptDecision.MASTERED:
                level["status"] = "mastered"

                self.save_history()

                return report

            if decision is AttemptDecision.STOP:
                level["status"] = "unresolved"

                self.save_history()

                return None

            if attempt_index == self.args.max_attempts:
                level["status"] = "attempt_budget_exhausted"

                self.save_history()

                return None

            self.navigate(
                report,
                OutcomeAction.RETRY,
            )

        return None

    def run(self):
        for level_index in range(
            1,
            self.args.levels + 1,
        ):
            report = self.run_level(level_index)

            if report is None:
                self.history["status"] = "unresolved"

                self.save_history()

                return False

            if level_index < self.args.levels:
                self.navigate(
                    report,
                    OutcomeAction.ADVANCE,
                )

        self.history["status"] = "completed"

        self.save_history()

        return True


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--levels",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--max-attempts",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--max-shots",
        type=int,
        default=8,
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
        "--digit-templates",
        type=Path,
        default=Path("data/calibration/score_digits/train"),
    )

    parser.add_argument(
        "--scale",
        type=float,
        nargs=2,
        default=(2.0, 2.0),
    )

    parser.add_argument(
        "--offset",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
    )

    parser.add_argument(
        "--record-flight",
        action="store_true",
    )

    parser.add_argument(
        "--seed-history",
        type=Path,
        action="append",
        default=[],
    )

    parser.add_argument(
        "--expected-sling-scale",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--expected-anchor",
        nargs=2,
        type=float,
    )

    parser.add_argument(
        "--expected-size",
        type=int,
        nargs=2,
        default=(1840, 1053),
    )

    parser.add_argument(
        "--allow-unverified-seed",
        action="store_true",
        help="Import an older history only when its level is manually verified",
    )

    args = parser.parse_args()

    if args.expected_sling_scale is not None and (
        not 0.6 <= args.expected_sling_scale <= 1.3
        or args.expected_anchor is None
        or args.levels != 1
    ):
        parser.error(
            "Explicit camera calibration requires one level and a verified anchor"
        )

    if (
        min(
            args.levels,
            args.max_attempts,
            args.max_shots,
        )
        <= 0
    ):
        parser.error("Gameplay budgets must be positive")

    agent = AutonomousAgent(args)

    try:
        completed = agent.run()

    except KeyboardInterrupt:
        agent.history["status"] = "interrupted"
        agent.save_history()
        raise

    except Exception as error:
        agent.history["status"] = "error"
        agent.history["error"] = str(error)
        agent.save_history()
        raise

    print("\n========== AUTONOMOUS SESSION ==========")
    print(f"Completed: {completed}")

    mastered = sum(level["status"] == "mastered" for level in agent.history["levels"])

    attempts = sum(len(level["attempts"]) for level in agent.history["levels"])

    shots = sum(
        report.get("executed") is True
        for level in agent.history["levels"]
        for attempt in level["attempts"]
        for report in attempt["shots"]
    )

    print(f"Mastered levels: {mastered}")
    print(f"Attempts: {attempts}")
    print(f"Shots: {shots}")
    print(f"Elapsed: {perf_counter() - agent.started:.3f}s")
    print(json.dumps(agent.history["metrics"], indent=2))
    print(f"History: {agent.root / 'history.json'}")

    if not completed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
