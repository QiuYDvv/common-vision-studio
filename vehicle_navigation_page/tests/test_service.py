from __future__ import annotations

import time

from flask import Flask

from camera_capture_page.app import CameraCaptureService, CaptureSettings
from vehicle_navigation_page.app import (
    VehicleNavigationService,
    VehicleNavigationSettings,
    create_blueprint,
)


def wait_for(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def make_service(tmp_path) -> tuple[CameraCaptureService, VehicleNavigationService]:
    camera = CameraCaptureService(
        CaptureSettings(width=320, height=180, fps=30),
        capture_dir=tmp_path / "captures",
        synthetic=True,
    )
    settings = VehicleNavigationSettings(
        require_calibration=False,
        require_metric_perspective=False,
        target_enabled=False,
    )
    return camera, VehicleNavigationService(camera, settings)


def test_service_consumes_shared_camera_without_vehicle_output(tmp_path) -> None:
    camera, service = make_service(tmp_path)
    try:
        state = service.start()
        assert state["output_only"]
        assert wait_for(lambda: service.latest_results()["frame_id"] is not None)
        state = service.status()
        assert state["running"]
        assert state["camera"]["active_backend"] == "synthetic"
        assert state["results"]["frame_id"] is not None
        assert state["results"]["control_allowed"] in {True, False}
        service.stop()
        assert not service.running
        assert camera.running
    finally:
        service.close()
        camera.stop()


def test_blueprint_exposes_page_results_route_and_settings(tmp_path) -> None:
    camera, service = make_service(tmp_path)
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(service))
    client = app.test_client()
    try:
        assert client.get("/vehicle-navigation/").status_code == 200
        assert client.get("/vehicle-navigation/api/health").get_json()["output_only"]
        response = client.post("/vehicle-navigation/api/route", json={"commands": ["left", "straight"]})
        assert response.status_code == 200
        assert response.get_json()["commands"] == ["left", "straight"]
        bad = client.post("/vehicle-navigation/api/route", json={"commands": ["reverse"]})
        assert bad.status_code == 400
        settings = client.post("/vehicle-navigation/api/settings", json={"polarity": "bright", "roi_top_ratio": 0.25})
        assert settings.status_code == 200
        assert settings.get_json()["settings"]["polarity"] == "bright"
        assert client.get("/vehicle-navigation/api/results/latest").status_code == 200
    finally:
        service.close()
        camera.stop()
