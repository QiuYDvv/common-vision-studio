"""已知三维点或平面目标的 solvePnP 位姿估计。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .calibration import CameraCalibration
from .transforms import RigidTransform


@dataclass(frozen=True, slots=True)
class PoseMeasurement:
    valid: bool
    method: str
    object_to_camera: RigidTransform | None
    object_to_target: RigidTransform | None
    reprojection_error_px: float | None
    point_count: int
    calibration_id: str
    failure_reason: str | None = None

    @property
    def distance_m(self) -> float | None:
        if self.object_to_camera is None:
            return None
        return float(np.linalg.norm(self.object_to_camera.translation))

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "method": self.method,
            "object_to_camera": None if self.object_to_camera is None else self.object_to_camera.to_dict(),
            "object_to_target": None if self.object_to_target is None else self.object_to_target.to_dict(),
            "distance_m": None if self.distance_m is None else round(self.distance_m, 6),
            "reprojection_error_px": None if self.reprojection_error_px is None else round(self.reprojection_error_px, 5),
            "point_count": self.point_count,
            "calibration_id": self.calibration_id,
            "failure_reason": self.failure_reason,
        }


def square_object_points(side_length_m: float) -> np.ndarray:
    if not np.isfinite(side_length_m) or side_length_m <= 0:
        raise ValueError("方形边长必须大于 0")
    half = float(side_length_m) / 2.0
    return np.asarray(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )


def estimate_pose(
    camera: CameraCalibration,
    image_points: np.ndarray,
    object_points: np.ndarray | None = None,
    *,
    square_side_m: float | None = None,
    object_frame: str = "object",
    camera_to_target: RigidTransform | None = None,
    max_reprojection_error_px: float = 3.0,
    use_ransac: bool = True,
) -> PoseMeasurement:
    image = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    square = square_side_m is not None
    objects = square_object_points(float(square_side_m)) if square else np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    if len(image) != len(objects) or len(image) < 4:
        raise ValueError("solvePnP 至少需要四组一一对应的点")
    if not np.all(np.isfinite(image)) or not np.all(np.isfinite(objects)):
        raise ValueError("PnP 点包含非有限值")

    planar = np.linalg.matrix_rank(objects - objects.mean(axis=0), tol=1e-9) <= 2
    if square:
        flag, method = cv2.SOLVEPNP_IPPE_SQUARE, "solvepnp_ippe_square"
    elif planar:
        flag, method = cv2.SOLVEPNP_IPPE, "solvepnp_ippe"
    else:
        flag, method = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP), "solvepnp_sqpnp"

    success = False
    rvec = tvec = None
    if use_ransac and len(image) >= 6 and not square:
        success, rvec, tvec, _ = cv2.solvePnPRansac(
            objects, image, camera.camera_matrix, camera.dist_coeffs,
            flags=cv2.SOLVEPNP_EPNP, reprojectionError=max_reprojection_error_px,
            iterationsCount=100, confidence=0.995,
        )
        method += "_ransac"
    else:
        success, rvec, tvec = cv2.solvePnP(objects, image, camera.camera_matrix, camera.dist_coeffs, flags=flag)
    if not success or rvec is None or tvec is None or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
        return PoseMeasurement(False, method, None, None, None, len(image), camera.calibration_id, "solvepnp_failed")

    if hasattr(cv2, "solvePnPRefineLM") and len(image) >= 4:
        try:
            rvec, tvec = cv2.solvePnPRefineLM(objects, image, camera.camera_matrix, camera.dist_coeffs, rvec, tvec)
        except cv2.error:
            pass
    transform = RigidTransform.from_rvec_tvec(rvec, tvec, source_frame=object_frame, target_frame="camera")
    depths = transform.apply(objects)[:, 2]
    projected, _ = cv2.projectPoints(objects, rvec, tvec, camera.camera_matrix, camera.dist_coeffs)
    error = float(np.sqrt(np.mean(np.sum(np.square(projected.reshape(-1, 2) - image), axis=1))))
    if np.any(depths <= 0):
        return PoseMeasurement(False, method, transform, None, error, len(image), camera.calibration_id, "object_behind_camera")
    target_pose = None if camera_to_target is None else camera_to_target.compose(transform)
    if error > max_reprojection_error_px:
        return PoseMeasurement(False, method, transform, target_pose, error, len(image), camera.calibration_id, "pnp_reprojection_error")
    return PoseMeasurement(True, method, transform, target_pose, error, len(image), camera.calibration_id)
