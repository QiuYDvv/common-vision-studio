from __future__ import annotations

import cv2
import numpy as np

from ball_tracking_desktop.camera import CameraSource
from ball_tracking_desktop.config import CameraConfig


def test_undistort_keeps_frame_shape_when_calibration_is_scaled(tmp_path) -> None:
    calibration = tmp_path / "calibration.npz"
    np.savez(
        calibration,
        camera_matrix=np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]]),
        dist_coeffs=np.zeros(5),
        image_size=np.array([100, 80]),
        quality_pass=np.asarray(True),
    )
    source = CameraSource(CameraConfig(calibration_path=str(calibration), require_calibration=True))
    image = np.zeros((160, 200, 3), dtype=np.uint8)
    corrected = source.undistort(image)
    assert corrected.shape == image.shape
    assert source.calibration_loaded


def test_synthetic_source_returns_frames() -> None:
    source = CameraSource(CameraConfig(width=64, height=48, synthetic=True, require_calibration=False))
    try:
        frame = source.wait_for_frame(timeout=1.0)
        assert frame is not None
        assert frame.image.shape == (48, 64, 3)
        assert cv2.countNonZero(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)) > 0
    finally:
        source.close()
