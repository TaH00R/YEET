import json
import subprocess
import time
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GameWindow:
    address: str
    title: str
    x: int
    y: int
    width: int
    height: int
    monitor: int
    xwayland: bool

    @property
    def geometry(self) -> str:
        return f"{self.x},{self.y} {self.width}x{self.height}"


def find_game_window() -> GameWindow:
    result = subprocess.run(
        ["hyprctl", "clients", "-j"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )

    clients = json.loads(result.stdout)

    for client in clients:
        if client["class"].lower() == "angrybirds.exe":
            return GameWindow(
                address=client["address"],
                title=client["title"],
                x=client["at"][0],
                y=client["at"][1],
                width=client["size"][0],
                height=client["size"][1],
                monitor=client["monitor"],
                xwayland=client["xwayland"],
            )

    raise RuntimeError("Angry Birds window not found")


def is_game_focused(window: GameWindow) -> bool:
    result = subprocess.run(
        ["hyprctl", "activewindow", "-j"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )

    active = json.loads(result.stdout)

    return active.get("address") == window.address


def focus_game_window(
    timeout: float = 2.0,
    poll_interval: float = 0.05,
) -> GameWindow:
    if timeout <= 0 or poll_interval <= 0:
        raise ValueError("Timeout and poll interval must be positive")

    window = find_game_window()

    if is_game_focused(window):
        return window

    result = subprocess.run(
        [
            "hyprctl",
            "dispatch",
            'hl.dsp.focus({window = "class:angrybirds.exe"})',
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )

    if result.stdout.strip() != "ok":
        raise RuntimeError(f"Window focus failed: {result.stdout.strip()}")

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if is_game_focused(window):
            return find_game_window()

        time.sleep(poll_interval)

    raise TimeoutError("Failed to focus Angry Birds window")
