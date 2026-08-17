from __future__ import annotations

import cv2
import numpy as np

from camera_calibration_page.app import CameraCalibrationService, create_app


def make_service(tmp_path):
    capture_dir = tmp_path / "captures"
    output_dir = tmp_path / "outputs"
    capture_dir.mkdir()
    output_dir.mkdir()
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    image[:, :50] = (20, 80, 160)
    image[:, 50:] = (160, 80, 20)
    capture_path = capture_dir / "calibration_001.jpg"
    assert cv2.imwrite(str(capture_path), image)

    camera_matrix = np.array(
        [[70.0, 0.0, 50.0], [0.0, 70.0, 40.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    np.savez(
        output_dir / "calibration_result.npz",
        camera_matrix=camera_matrix,
        dist_coeffs=np.array([0.01, -0.001, 0.0, 0.0, 0.0], dtype=np.float64),
        image_size=np.array([100, 80], dtype=np.int32),
        rms_error=np.array(0.1),
        mean_reprojection_error=np.array(0.1),
        max_reprojection_error=np.array(0.2),
        per_image_errors=np.array([0.1]),
    )
    return CameraCalibrationService(
        capture_dir=capture_dir,
        output_dir=output_dir,
        synthetic=True,
    )


def test_undistorted_capture_is_cached_and_decodable(tmp_path) -> None:
    service = make_service(tmp_path)

    first = service.undistorted_capture("calibration_001.jpg")
    second = service.undistorted_capture("calibration_001.jpg")

    assert first == second
    decoded = cv2.imdecode(np.frombuffer(first, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (80, 100, 3)


def test_undistorted_route_and_invalid_name(tmp_path) -> None:
    service = make_service(tmp_path)
    client = create_app(service).test_client()

    response = client.get("/camera-calibration/undistorted/calibration_001.jpg")
    assert response.status_code == 200
    assert response.mimetype == "image/jpeg"
    assert response.data

    invalid = client.get("/camera-calibration/undistorted/../calibration_result.npz")
    assert invalid.status_code in {404, 308}
