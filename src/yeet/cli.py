import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path

from yeet.profiles import PROFILES

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = {"play": "autoplay.py", "plan": "play_level.py"}


def requests_execution(options):
    return any(
        len(option) > 2 and "--execute".startswith(option.split("=")[0])
        for option in options
    )


def main(arguments=None):
    parser = argparse.ArgumentParser(
        prog="yeet",
        description="Autonomous Angry Birds agent. Run it from its source checkout; "
        "paths are relative to the project directory.",
        epilog="Use 'yeet play --help' or 'yeet plan --help' for all options.",
    )
    parser.add_argument("--version", action="version", version=version("yeet"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "play", help="play levels autonomously and save a campaign", add_help=False
    )
    commands.add_parser(
        "plan", help="plan one shot on the open level without firing", add_help=False
    )

    options, forwarded = parser.parse_known_args(arguments)
    script = ROOT / "scripts" / SCRIPTS[options.command]

    if not script.is_file():
        parser.error(f"{script} not found; run yeet from its source checkout")

    environment = dict(os.environ)

    if options.command == "plan":
        if requests_execution(forwarded):
            parser.error("plan never fires; use 'yeet play' to play")

        environment = {**PROFILES["full"], **environment}

    os.chdir(ROOT)
    sys.stdout.flush()
    os.execve(sys.executable, [sys.executable, str(script), *forwarded], environment)
