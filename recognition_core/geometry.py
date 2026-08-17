"""相机标定、姿态和几何辅助函数。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .contracts import BoundingBox, Point2D, PoseEstimate


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    path: Path
    quality_pass: bool | None = None
    rms_error_px: float | None = None
    mean_error_px: float | None = None
    max_error_px: float | None = None

    @classmethod
    def load(cls, path: str | Path) -> CameraCalibration:
        input_path = Path(path)
        if not input_path.is_file():
            raise FileNotFoundError(f"找不到相机标定文件：{input_path}")
        with np.load(input_path, allow_pickle=False) as data:
            matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
            distortion = np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(-1, 1)
            size_values = np.asarray(data["image_size"]).reshape(-1)
            quality_pass = bool(np.asarray(data["quality_pass"]).item()) if "quality_pass" in data.files else None
            rms_error = float(np.asarray(data["rms_error"]).item()) if "rms_error" in data.files else None
            mean_error = (
                float(np.asarray(data["mean_reprojection_error"]).item())
                if "mean_reprojection_error" in data.files else None
            )
            max_error = (
                float(np.asarray(data["max_reprojection_error"]).item())
                if "max_reprojection_error" in data.files else None
            )
        if matrix.shape != (3, 3) or len(size_values) < 2:
            raise ValueError("相机标定文件格式无效")
        size = (int(size_values[0]), int(size_values[1]))
        if min(size) <= 0 or not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(distortion)):
            raise ValueError("相机标定参数无效")
        return cls(
            matrix, distortion, size, input_path.resolve(), quality_pass,
            rms_error, mean_error, max_error,
        )

    def matches(self, frame: np.ndarray) -> bool:
        return frame.ndim >= 2 and (int(frame.shape[1]), int(frame.shape[0])) == self.image_size

    @property
    def control_ready(self) -> bool:
        """Only a calibration produced by the quality-gated workflow is trusted for control."""
        return self.quality_pass is True


def bbox_from_points(points: np.ndarray) -> BoundingBox:
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("目标点无效")
    return BoundingBox(float(values[:, 0].min()), float(values[:, 1].min()), float(values[:, 0].max()), float(values[:, 1].max()))


def center_from_points(points: np.ndarray) -> Point2D:
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    mean = values.mean(axis=0)
    return Point2D(float(mean[0]), float(mean[1]))


def _rotation_matrix_to_quaternion(matrix: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (m[2, 1] - m[1, 2]) / scale
        qy = (m[0, 2] - m[2, 0]) / scale
        qz = (m[1, 0] - m[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(m)))
        if index == 0:
            scale = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            qw, qx = (m[2, 1] - m[1, 2]) / scale, 0.25 * scale
            qy, qz = (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale
        elif index == 1:
            scale = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            qw, qy = (m[0, 2] - m[2, 0]) / scale, 0.25 * scale
            qx, qz = (m[0, 1] + m[1, 0]) / scale, (m[1, 2] + m[2, 1]) / scale
        else:
            scale = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            qw, qz = (m[1, 0] - m[0, 1]) / scale, 0.25 * scale
            qx, qy = (m[0, 2] + m[2, 0]) / scale, (m[1, 2] + m[2, 1]) / scale
    quaternion = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    quaternion /= max(float(np.linalg.norm(quaternion)), 1e-12)
    return tuple(float(value) for value in quaternion)  # type: ignore[return-value]


def estimate_square_pose(
    corners: np.ndarray,
    side_length_m: float,
    camera_matrix: np.ndarray | None,
    dist_coeffs: np.ndarray | None,
    *,
    max_reprojection_error_px: float = 3.0,
    min_depth_m: float = 0.02,
    max_depth_m: float = 100.0,
) -> PoseEstimate | None:
    if camera_matrix is None or dist_coeffs is None or side_length_m <= 0:
        return None
    image_points = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    distortion = np.asarray(dist_coeffs, dtype=np.float64)
    if (
        matrix.shape != (3, 3)
        or not np.all(np.isfinite(image_points))
        or not np.all(np.isfinite(matrix))
        or not np.all(np.isfinite(distortion))
        or max_reprojection_error_px <= 0
        or min_depth_m <= 0
        or max_depth_m <= min_depth_m
    ):
        return None
    half = float(side_length_m) / 2.0
    object_points = np.asarray(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        matrix,
        distortion,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not success or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
        return None
    depth = float(tvec.reshape(3)[2])
    if depth < min_depth_m or depth > max_depth_m:
        return None
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, distortion)
    error = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - image_points) ** 2, axis=1))))
    if not np.isfinite(error) or error > max_reprojection_error_px:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    return PoseEstimate(
        translation_m=tuple(float(value) for value in tvec.reshape(3)),  # type: ignore[arg-type]
        rotation_quaternion=_rotation_matrix_to_quaternion(rotation),
        rotation_rvec=tuple(float(value) for value in rvec.reshape(3)),  # type: ignore[arg-type]
        reprojection_error_px=error,
    )
