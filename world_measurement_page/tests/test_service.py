from __future__ import annotations

import time

import numpy as np
from flask import Flask

from camera_capture_page.app import CameraCaptureService, CaptureSettings
from world_measurement_page.app import WorldMeasurementService, WorldMeasurementSettings, create_blueprint


def wait_for(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def make_service(tmp_path) -> tuple[CameraCaptureService, WorldMeasurementService]:
    calibration = tmp_path / "camera.npz"
    np.savez_compressed(
        calibration,
        camera_matrix=np.asarray([[300.0, 0.0, 160.0], [0.0, 300.0, 90.0], [0.0, 0.0, 1.0]]),
        dist_coeffs=np.zeros(5),
        image_size=np.asarray([320, 180]),
        rms_error=np.asarray(0.25),
        mean_reprojection_error=np.asarray(0.20),
        max_reprojection_error=np.asarray(0.40),
    )
    camera = CameraCaptureService(
        CaptureSettings(width=320, height=180, fps=30),
        capture_dir=tmp_path / "captures",
        synthetic=True,
    )
    service = WorldMeasurementService(
        camera,
        WorldMeasurementSettings(
            camera_calibration_path=str(calibration),
            profile_path=str(tmp_path / "world-profile.json"),
            preview_fps=20.0,
        ),
    )
    return camera, service


def test_service_starts_shared_camera_and_provides_bearing(tmp_path) -> None:
    camera, service = make_service(tmp_path)
    try:
        service.start()
        assert wait_for(lambda: service.status()["frame_size"] == [320, 180])
        result = service.measure_pixel({"x": 160, "y": 90, "pixel_space": "pixel_raw"})
        assert result["valid"]
        assert result["method"] == "bearing_only"
        assert abs(result["bearing_deg"]) < 1e-6
        assert service.status()["output_only"]
        service.stop()
        assert not camera.running
    finally:
        service.close()
        camera.stop()


def test_blueprint_calibrates_homography_and_returns_metric_point(tmp_path) -> None:
    camera, service = make_service(tmp_path)
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(service))
    client = app.test_client()
    try:
        assert client.get("/world-measurement/").status_code == 200
        assert client.get("/world-measurement/api/health").get_json()["output_only"]
        assert client.post("/world-measurement/api/start", json={}).status_code == 200
        assert wait_for(lambda: service.status()["frame_size"] == [320, 180])
        response = client.post("/world-measurement/api/calibrate/ground", json={
            "image_points": [[80, 40], [240, 40], [240, 160], [80, 160]],
            "plane_points_m": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "pixel_space": "pixel_raw",
        })
        assert response.status_code == 200
        assert (tmp_path / "world-profile.json").is_file()
        measured = client.post("/world-measurement/api/measure", json={"x": 160, "y": 100, "pixel_space": "pixel_raw"})
        assert measured.status_code == 200
        data = measured.get_json()
        assert data["method"] == "ground_homography"
        assert abs(data["position_m"]["x"] - 0.5) < 1e-5
        assert abs(data["position_m"]["y"] - 0.5) < 1e-5
        ranged = client.post("/world-measurement/api/range", json={
            "bbox": [130, 60, 190, 120], "physical_width_m": 0.2,
        })
        assert ranged.status_code == 200
        assert ranged.get_json()["method"] == "known_size_approx"
        assert client.get("/world-measurement/birdseye.jpg").status_code == 200
    finally:
        service.close()
        camera.stop()
