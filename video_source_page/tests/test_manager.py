from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from flask import Flask

from camera_capture_page.app import CameraCaptureService, CaptureSettings
from video_source_page.app import create_blueprint
from video_source_page.core.manager import VideoSourceManager
from video_source_page.core.models import SourceFrame, SourceInfo, VideoSourceSettings, redact_uri
from video_source_page.core.sources import SourceError, VideoSource
from video_source_page.core.sources.ffmpeg_stream import FfmpegVideoSource


def wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class FailingSource(VideoSource):
    def open(self) -> None:
        raise SourceError("planned open failure")

    def read(self, timeout_seconds: float) -> SourceFrame:
        raise AssertionError("read should not run")

    def close(self) -> None:
        return None


class SyntheticNetworkSource(VideoSource):
    def __init__(self) -> None:
        self.info = SourceInfo(96, 54, 30.0, "fake")
        self.closed = False
        self.counter = 0

    def open(self) -> None:
        self.closed = False

    def read(self, timeout_seconds: float) -> SourceFrame:
        if self.closed:
            raise SourceError("closed")
        time.sleep(0.004)
        self.counter += 1
        frame = np.full((54, 96, 3), self.counter % 255, np.uint8)
        return SourceFrame(frame, time.monotonic())

    def close(self) -> None:
        self.closed = True


def test_settings_validate_and_redact_credentials() -> None:
    settings = VideoSourceSettings.from_mapping({
        "kind": "rtsp", "uri": "rtsp://user:secret@camera.local:8554/live?token=hidden",
    })
    assert settings.source_id.startswith("rtsp-")
    assert settings.to_dict()["uri"] == "rtsp://***@camera.local:8554/live"
    assert "secret" not in redact_uri(settings.uri)


def test_live_ffprobe_is_bounded_to_one_packet(tmp_path: Path, monkeypatch) -> None:
    commands: list[list[str]] = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(
            returncode=0,
            stdout=(
                b'{"streams":[{"width":640,"height":360,'
                b'"avg_frame_rate":"25/1","codec_name":"h264"}]}'
            ),
            stderr=b"",
        )

    monkeypatch.setattr("video_source_page.core.sources.ffmpeg_stream.subprocess.run", fake_run)
    source = FfmpegVideoSource(
        VideoSourceSettings(kind="rtsp", uri="rtsp://camera.local/live"),
        tmp_path,
    )
    source._input = source._input_value()
    info = source._probe()

    assert info.width == 640
    assert "-read_intervals" in commands[0]
    assert commands[0][commands[0].index("-read_intervals") + 1] == "%+#1"


def test_udp_with_explicit_output_size_skips_separate_probe(tmp_path: Path, monkeypatch) -> None:
    source = FfmpegVideoSource(
        VideoSourceSettings(
            kind="udp", uri="udp://127.0.0.1:5000",
            output_width=320, output_height=180, expected_fps=30,
        ),
        tmp_path,
    )
    monkeypatch.setattr(source, "_probe", lambda: (_ for _ in ()).throw(AssertionError("unexpected probe")))

    info = source._discover_info()

    assert (info.width, info.height, info.fps) == (320, 180, 30)
    assert info.extra["probe_skipped"] is True
    input_options = source._input_options()
    assert "nobuffer" not in input_options
    assert "low_delay" in input_options
    assert "-analyzeduration" in input_options


def test_local_source_leases_keep_camera_alive_until_last_release(tmp_path: Path) -> None:
    camera = CameraCaptureService(
        CaptureSettings(width=160, height=120, fps=30),
        capture_dir=tmp_path / "captures", synthetic=True,
    )
    manager = VideoSourceManager(camera, media_root=tmp_path / "videos")
    try:
        manager.acquire("first")
        manager.acquire("second")
        assert wait_for(lambda: manager.latest_frame_packet() is not None)
        assert manager.status()["source"]["state"] == "streaming"
        manager.release("first")
        assert camera.running
        manager.release("second")
        assert not camera.running
    finally:
        manager.shutdown()


def test_wait_for_frame_blocks_and_shares_read_only_image(tmp_path: Path) -> None:
    camera = CameraCaptureService(
        CaptureSettings(width=160, height=120, fps=5),
        capture_dir=tmp_path / "captures", synthetic=True,
    )
    manager = VideoSourceManager(camera, media_root=tmp_path / "videos")
    try:
        manager.acquire("wait-test")
        first = manager.wait_for_frame(None, timeout=1.0)
        assert first is not None
        assert first.image.flags.writeable is False
        with np.testing.assert_raises(ValueError):
            first.image[0, 0] = 0

        started = time.monotonic()
        second = manager.wait_for_frame(first.frame_id, timeout=1.0)
        elapsed = time.monotonic() - started
        assert second is not None
        assert second.frame_id != first.frame_id
        assert elapsed >= 0.05
        assert second.image.flags.writeable is False
        assert manager.latest_frame_copy().flags.writeable is True
    finally:
        manager.shutdown()


def test_local_preview_encodes_only_while_stream_is_consumed(tmp_path: Path) -> None:
    camera = CameraCaptureService(
        CaptureSettings(width=160, height=120, fps=30),
        capture_dir=tmp_path / "captures", synthetic=True,
    )
    manager = VideoSourceManager(camera, media_root=tmp_path / "videos")
    stream = None
    try:
        manager.acquire("preview-test")
        assert manager.wait_for_frame(None, timeout=1.0) is not None
        time.sleep(0.1)
        assert camera.latest_jpeg is None

        stream = manager.frames()
        chunk = next(stream)
        assert chunk.startswith(b"--frame\r\nContent-Type: image/jpeg")
        assert camera.latest_jpeg is not None
    finally:
        if stream is not None:
            stream.close()
        manager.shutdown()


def test_external_source_reconnects_and_publishes_new_generation(tmp_path: Path) -> None:
    camera = CameraCaptureService(capture_dir=tmp_path / "captures", synthetic=True)
    attempts = 0

    def factory(settings: VideoSourceSettings, media_root: Path) -> VideoSource:
        nonlocal attempts
        attempts += 1
        return FailingSource() if attempts == 1 else SyntheticNetworkSource()

    manager = VideoSourceManager(
        camera,
        VideoSourceSettings(
            kind="rtsp", uri="rtsp://camera.local/live",
            stall_timeout_seconds=0.1, reconnect_initial_seconds=0.01,
            reconnect_max_seconds=0.02, preview_fps=30,
        ),
        media_root=tmp_path / "videos", source_factory=factory,
    )
    try:
        manager.acquire("test")
        assert wait_for(lambda: manager.latest_frame_packet() is not None)
        packet = manager.latest_frame_packet()
        assert packet is not None
        assert packet.source_generation == 1
        assert packet.image.shape == (54, 96, 3)
        state = manager.status()
        assert state["reconnect_count"] >= 1
        assert state["freshness"]["stale"] is False
        assert attempts >= 2
    finally:
        manager.shutdown()


def test_external_source_uses_open_timeout_until_first_frame(tmp_path: Path) -> None:
    camera = CameraCaptureService(capture_dir=tmp_path / "captures", synthetic=True)
    requested_timeouts: list[float] = []

    class RecordingSource(SyntheticNetworkSource):
        def read(self, timeout_seconds: float) -> SourceFrame:
            requested_timeouts.append(timeout_seconds)
            return super().read(timeout_seconds)

    manager = VideoSourceManager(
        camera,
        VideoSourceSettings(
            kind="udp", uri="udp://127.0.0.1:5000",
            open_timeout_seconds=0.7, stall_timeout_seconds=0.1,
        ),
        media_root=tmp_path / "videos",
        source_factory=lambda _settings, _root: RecordingSource(),
    )
    try:
        manager.acquire("test")
        assert wait_for(lambda: len(requested_timeouts) >= 2)
        assert requested_timeouts[0] == 0.7
        assert requested_timeouts[1] == 0.1
    finally:
        manager.shutdown()


def test_blueprint_exposes_page_status_and_rejects_wrong_scheme(tmp_path: Path) -> None:
    camera = CameraCaptureService(capture_dir=tmp_path / "captures", synthetic=True)
    manager = VideoSourceManager(camera, media_root=tmp_path / "videos")
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(manager, tmp_path / "profiles"))
    client = app.test_client()
    try:
        assert client.get("/video-source/").status_code == 200
        assert client.get("/video-source/api/status").status_code == 200
        response = client.post("/video-source/api/configure", json={"kind": "rtsp", "uri": "http://wrong"})
        assert response.status_code == 400
        assert client.post("/video-source/api/profiles/local", json={"kind": "local"}).status_code == 200
        profiles = client.get("/video-source/api/profiles").get_json()["profiles"]
        assert profiles[0]["name"] == "local"
    finally:
        manager.shutdown()
