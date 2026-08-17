from __future__ import annotations

import time

from flask import Flask

from camera_capture_page.app import CameraCaptureService, CaptureSettings
from recognition_core import RecognitionEngine
from recognition_core.recognizers import ColorRecognizer
from target_recognition_page.app import TargetRecognitionService, create_blueprint


def wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_service_and_blueprint_keep_shared_camera_running(tmp_path):
    camera = CameraCaptureService(
        CaptureSettings(width=320, height=180, fps=30), capture_dir=tmp_path / "captures", synthetic=True,
    )
    engine = RecognitionEngine()
    engine.register(ColorRecognizer())
    service = TargetRecognitionService(camera, engine=engine)
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(service))
    client = app.test_client()
    try:
        response = client.post("/target-recognition/api/start", json={})
        assert response.status_code == 200
        assert wait_for(lambda: service.latest_results()["frame_id"] is not None)
        result = client.get("/target-recognition/api/results/latest").get_json()
        assert result["schema_version"] == 1
        assert all({"category", "center", "bbox", "confidence", "pose", "distance_m", "timestamp"} <= set(target) for target in result["targets"])
        assert client.get("/target-recognition/api/health").status_code == 200
        assert client.get("/target-recognition/").status_code == 200
        assert client.post("/target-recognition/api/stop", json={}).status_code == 200
        assert camera.running
    finally:
        service.close()
        camera.stop()
