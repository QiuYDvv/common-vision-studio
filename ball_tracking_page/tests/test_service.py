from __future__ import annotations

import time

import numpy as np
import pytest
from flask import Flask

from ball_tracking_page.app import BallTrackingService, TrackingSettings, create_blueprint
from ball_tracking_page.core.models import AdaptiveFrameDetection
from camera_capture_page.app import CameraCaptureService, CaptureSettings


class _FakeCapture:
    def __init__(self, frames: list[np.ndarray | None]) -> None:
        self.frames = list(frames)
        self.released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.frames:
            frame = self.frames.pop(0)
        else:
            frame = np.zeros((24, 32, 3), dtype=np.uint8)
        return frame is not None, frame

    def release(self) -> None:
        self.released = True

    def get(self, _property: int) -> float:
        return 0.0


def test_tracking_settings_update_validates_and_keeps_relative_model_path(tmp_path) -> None:
    camera = CameraCaptureService(synthetic=True)
    service = BallTrackingService(camera, TrackingSettings(model_path=str(tmp_path / "model")))

    updated = service.update_settings({
        "mode": "performance",
        "image_size": 640,
        "confidence": 0.45,
        "iou_threshold": 0.65,
        "detection_interval": 3,
        "track_scale": 0.75,
    })

    assert updated["mode"] == "performance"
    assert updated["image_size"] == 640
    assert updated["detection_interval"] == 3
    assert updated["track_scale"] == 0.75

    with pytest.raises(ValueError):
        service.update_settings({"track_scale": 1.1})


def test_camera_snapshot_has_monotonic_frame_id() -> None:
    camera = CameraCaptureService(
        CaptureSettings(camera_backend="opencv", width=160, height=120, fps=30),
        synthetic=True,
    )
    camera.start()
    try:
        first = None
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            first = camera.latest_frame_snapshot()
            if first is not None:
                break
            time.sleep(0.01)
        assert first is not None
        time.sleep(0.05)
        second = camera.latest_frame_snapshot()
        assert second is not None
        assert second[0] >= first[0]
        assert second[2].shape[:2] == (120, 160)
    finally:
        camera.stop()


def test_camera_reconnects_after_consecutive_read_failures(monkeypatch, tmp_path) -> None:
    first = _FakeCapture([None, None])
    second = _FakeCapture([np.zeros((24, 32, 3), dtype=np.uint8)])
    cameras = iter((first, second))
    camera = CameraCaptureService(
        CaptureSettings(
            camera_backend="opencv",
            width=32,
            height=24,
        ),
        capture_dir=tmp_path,
    )
    monkeypatch.setattr(camera, "READ_FAILURE_THRESHOLD", 2)
    monkeypatch.setattr(camera, "RECONNECT_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(camera, "_open_opencv", lambda: next(cameras, None))

    camera.start()
    try:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            status = camera.status()
            if status["reconnect_count"] >= 1 and status["frame_count"] >= 1:
                break
            time.sleep(0.01)
        status = camera.status()
        assert first.released is True
        assert status["reconnect_count"] >= 1
        assert status["frame_count"] >= 1
        assert status["reconnecting"] is False
        assert status["camera_error"] is None
    finally:
        camera.stop()
    assert second.released is True


def test_camera_retries_when_initial_open_fails(monkeypatch, tmp_path) -> None:
    second = _FakeCapture([np.zeros((24, 32, 3), dtype=np.uint8)])
    attempts = 0

    def open_camera() -> _FakeCapture | None:
        nonlocal attempts
        attempts += 1
        return None if attempts == 1 else second

    camera = CameraCaptureService(
        CaptureSettings(
            camera_backend="opencv",
            width=32,
            height=24,
        ),
        capture_dir=tmp_path,
    )
    monkeypatch.setattr(camera, "RECONNECT_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(camera, "_open_opencv", open_camera)

    camera.start()
    try:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and camera.status()["frame_count"] == 0:
            time.sleep(0.01)
        assert attempts >= 2
        assert camera.status()["frame_count"] >= 1
    finally:
        camera.stop()
    assert second.released is True


def test_status_is_json_ready_without_loading_model(tmp_path) -> None:
    service = BallTrackingService(
        CameraCaptureService(synthetic=True),
        TrackingSettings(model_path=str(tmp_path / "missing-model")),
    )
    status = service.status()
    assert status["running"] is False
    assert status["model_exists"] is False
    assert status["result"] is None


def test_start_rejects_missing_model_before_acquiring_camera(tmp_path) -> None:
    camera = CameraCaptureService(synthetic=True)
    missing_model = tmp_path / "missing-model"
    service = BallTrackingService(
        camera,
        TrackingSettings(model_path=str(missing_model)),
    )
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(service))

    response = app.test_client().post("/ball-tracking/api/start")

    assert response.status_code == 409
    assert "钢球追踪模型不存在" in response.get_json()["error"]
    assert service.running is False
    assert service.detector is None
    assert camera.status()["running"] is False


def test_stale_result_cannot_remain_control_valid(tmp_path) -> None:
    service = BallTrackingService(
        CameraCaptureService(synthetic=True),
        TrackingSettings(model_path=str(tmp_path / "missing-model")),
    )
    service.last_result = AdaptiveFrameDetection((), 0.0, 0.0, 0, 0, 1, tracking_valid=True)
    service.last_result_capture_monotonic = time.monotonic() - 0.20
    service.last_source_generation = 3
    service.last_source_freshness = {"source_generation": 3, "stale": False}
    result = service.status()["result"]
    assert result["result_stale"]
    assert not result["tracking_valid"]
    assert not result["control_valid"]
