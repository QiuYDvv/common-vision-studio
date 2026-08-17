"""Repository-wide safety guard for the default software test suite."""

from __future__ import annotations

import socket
from os import PathLike

import cv2
import pytest
import serial


@pytest.fixture(autouse=True)
def block_physical_io_in_software_tests(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail fast if an unmarked test attempts network, camera, or serial I/O."""

    if request.node.get_closest_marker("hardware") is not None:
        return

    def blocked(*_args, **_kwargs):
        raise AssertionError("software tests must not access network, camera, or serial hardware")

    original_video_capture = cv2.VideoCapture

    def safe_video_capture(source=0, *args, **kwargs):
        source_text = str(source).lower()
        if (
            isinstance(source, int)
            or not isinstance(source, (str, PathLike))
            or source_text.startswith(("/dev/video", "rtsp://", "http://", "https://", "udp://", "tcp://"))
        ):
            return blocked(source, *args, **kwargs)
        return original_video_capture(source, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(cv2, "VideoCapture", safe_video_capture)
    monkeypatch.setattr(serial, "Serial", blocked)
