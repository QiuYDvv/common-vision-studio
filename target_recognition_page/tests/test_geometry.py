from __future__ import annotations

import cv2
import numpy as np
import pytest

from recognition_core.geometry import estimate_square_pose


def _camera() -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray([[700.0, 0.0, 320.0], [0.0, 700.0, 240.0], [0.0, 0.0, 1.0]])
    return matrix, np.zeros((5, 1), np.float64)


def test_square_pose_accepts_positive_depth_with_low_reprojection_error() -> None:
    matrix, distortion = _camera()
    half = 0.025
    object_points = np.asarray(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        np.float64,
    )
    corners, _ = cv2.projectPoints(
        object_points,
        np.asarray([0.08, -0.04, 0.02]),
        np.asarray([0.01, -0.02, 0.60]),
        matrix,
        distortion,
    )
    pose = estimate_square_pose(corners, 0.05, matrix, distortion)
    assert pose is not None
    assert pose.translation_m[2] == pytest.approx(0.60, abs=0.01)
    assert pose.reprojection_error_px < 0.5


def test_square_pose_rejects_nonphysical_and_high_error_solutions(monkeypatch) -> None:
    matrix, distortion = _camera()
    corners = np.asarray([[290, 210], [350, 210], [350, 270], [290, 270]], np.float64)

    def behind(*args, **kwargs):
        return True, np.zeros((3, 1), np.float64), np.asarray([[0.0], [0.0], [-0.5]])

    monkeypatch.setattr(cv2, "solvePnP", behind)
    assert estimate_square_pose(corners, 0.05, matrix, distortion) is None

    def wrong(*args, **kwargs):
        return True, np.zeros((3, 1), np.float64), np.asarray([[0.0], [0.0], [4.0]])

    monkeypatch.setattr(cv2, "solvePnP", wrong)
    assert estimate_square_pose(corners, 0.05, matrix, distortion, max_reprojection_error_px=0.5) is None
