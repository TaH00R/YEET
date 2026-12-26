import sys

import pytest

from yeet import cli


@pytest.fixture
def launched(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.os, "chdir", lambda path: None)
    monkeypatch.setattr(cli.os, "execve", lambda *call: calls.append(call))

    return calls


def test_play_forwards_every_option(launched):
    cli.main(["play", "--output", "run", "--levels", "3", "--resume"])

    program, command, _ = launched[0]

    assert program == sys.executable
    assert command[1] == str(cli.ROOT / "scripts" / "autoplay.py")
    assert command[2:] == ["--output", "run", "--levels", "3", "--resume"]


def test_play_help_reaches_the_campaign_script(launched):
    cli.main(["play", "--help"])

    assert launched[0][1][2:] == ["--help"]


def test_plan_uses_the_full_profile_unless_overridden(launched, monkeypatch):
    monkeypatch.setenv("YEET_ROUTED_PERCEPTION", "0")
    cli.main(["plan", "--output", "dry"])

    _, command, environment = launched[0]

    assert command[1].endswith("play_level.py")
    assert environment["YEET_REFINED_PERCEPTION"] == "1"
    assert environment["YEET_ROUTED_PERCEPTION"] == "0"


@pytest.mark.parametrize("option", ["--execute", "--exec", "--e"])
def test_plan_never_fires(launched, option):
    with pytest.raises(SystemExit):
        cli.main(["plan", "--output", "dry", option])

    assert not launched


def test_plan_accepts_expected_options(launched):
    cli.main(["plan", "--output", "dry", "--expected-birds", "4"])

    assert launched


@pytest.mark.parametrize("arguments", [[], ["fly"]])
def test_unknown_commands_are_rejected(launched, arguments):
    with pytest.raises(SystemExit):
        cli.main(arguments)

    assert not launched
