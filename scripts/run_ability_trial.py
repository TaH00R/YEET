import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PLAN_ROOT = ROOT / "data/detection/live_ability"
TRIAL_ROOT = ROOT / "data/gameplay/ability"


def run_script(name, arguments):
    command = [
        sys.executable,
        str(ROOT / "scripts" / name),
        *map(str, arguments),
    ]

    result = subprocess.run(
        command,
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(
                    None,
                    [
                        str(ROOT / "src"),
                        os.environ.get("PYTHONPATH"),
                    ],
                )
            ),
        },
        check=False,
    )

    return result.returncode


def load_plan(directory):
    path = directory / "results.json"

    if not path.is_file():
        raise FileNotFoundError(path)

    report = json.loads(path.read_text())
    selected = report.get("selected")

    if not isinstance(selected, dict):
        raise TypeError("No selected plan")

    if selected.get("status") != "planned":
        raise RuntimeError("Planning unsuccessful")

    if not selected.get("productive"):
        raise RuntimeError("Unproductive shot")

    if not selected.get("release_valid"):
        raise RuntimeError("Invalid release position")

    if not selected.get("uses_ability"):
        raise RuntimeError("Selected shot does not use an ability")

    if selected.get("ability") != "accelerate":
        raise RuntimeError("Unsupported ability")

    return selected


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reuse-plan", type=Path)
    parser.add_argument("--standard-rules", action="store_true")
    parser.add_argument("--execute", action="store_true")

    args = parser.parse_args()

    if args.trial <= 0 or args.frames <= 0:
        parser.error("Invalid trial configuration")

    if not args.standard_rules:
        parser.error("Explicit standard-rules verification required")

    plan_directory = PLAN_ROOT / f"chuck_v{args.trial}"
    trial_directory = TRIAL_ROOT / f"chuck_trial{args.trial:02d}"

    if trial_directory.exists():
        parser.error(f"Trial already exists: {trial_directory}")

    print("========== YEET ABILITY TRIAL ==========", flush=True)
    print(f"Trial: {args.trial}", flush=True)
    print(f"Execution enabled: {args.execute}", flush=True)

    if args.reuse_plan is None:
        if plan_directory.exists():
            parser.error(f"Plan already exists: {plan_directory}")

        arguments = [
            "--expected-bird",
            "chuck",
            "--standard-rules",
            "--frames",
            args.frames,
            "--output",
            plan_directory,
        ]

        if args.reference is not None:
            arguments.extend(["--loaded-reference", args.reference.resolve()])

        if run_script("live_ability_shadow.py", arguments) != 0:
            raise SystemExit("Live planning failed")

    else:
        plan_directory = args.reuse_plan.resolve()

    selected = load_plan(plan_directory)

    print("\n========== VERIFIED PLAN ==========", flush=True)
    print(f"Ability: {selected['ability']}", flush=True)
    print(f"Activation: {selected['activation_time']:.6f}s", flush=True)
    print(f"Utility: {selected['utility']:.3f}", flush=True)

    arguments = [
        "--plan",
        plan_directory,
        "--output",
        trial_directory,
        "--standard-rules",
    ]

    if args.execute:
        arguments.append("--execute")

    status = run_script(
        "execute_chuck_shadow.py",
        arguments,
    )

    if status != 0:
        raise SystemExit("Controlled execution failed")

    if not args.execute:
        print("Dry run complete")
        return

    result_path = trial_directory / "results.json"

    if not result_path.is_file():
        raise SystemExit("Missing execution report")

    result = json.loads(result_path.read_text())

    print("\n========== TRIAL SUMMARY ==========")
    print(f"Released: {result['shot_released']}")
    print(f"Activated: {result['activation_input_sent']}")
    print(f"Effect verified: {result['activation_effect_verified']}")
    print(f"Tracking samples: {len(result['tracking_samples'])}")
    print(f"Timing error: {result['activation_error_ms']} ms")
    print(f"Output: {trial_directory}")

    if not result["activation_input_sent"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
