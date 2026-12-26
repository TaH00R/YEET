import socket

import pytest

from yeet.control.input_daemon import input_socket_path, verify_input_daemon


def test_configured_socket_takes_precedence():
    environment = {"YDOTOOL_SOCKET": "/a/socket", "XDG_RUNTIME_DIR": "/run"}

    assert str(input_socket_path(environment)) == "/a/socket"


def test_missing_socket_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="Input daemon unavailable"):
        verify_input_daemon({"XDG_RUNTIME_DIR": str(tmp_path)})


def test_available_socket(tmp_path):
    path = tmp_path / ".ydotool_socket"

    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as server:
        server.bind(str(path))

        assert verify_input_daemon({"XDG_RUNTIME_DIR": str(tmp_path)}) == path
