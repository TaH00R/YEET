import os
import socket
from pathlib import Path


def input_socket_path(environment=None):
    environment = os.environ if environment is None else environment

    configured = environment.get("YDOTOOL_SOCKET")

    if configured:
        return Path(configured)

    runtime = environment.get("XDG_RUNTIME_DIR")

    return Path(runtime or "/tmp") / ".ydotool_socket"


def verify_input_daemon(environment=None):
    path = input_socket_path(environment)

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
            client.connect(str(path))
    except OSError as error:
        raise RuntimeError(
            f"Input daemon unavailable at {path}: restart ydotoold "
            "or set YDOTOOL_SOCKET"
        ) from error

    return path
