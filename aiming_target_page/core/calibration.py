from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(slots=True)
class CameraCalibrationModel:
    path: Path
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    quality_pass: bool | None = None
    rms_error_px: float | None = None
    mean_error_px: float | None = None
    max_error_px: float | None = None

    @classmethod
    def load(cls, path: str | Path) -> CameraCalibrationModel:
        input_path = Path(path)
        if not input_path.exists():
            raise FileNotFoundError(f"找不到相机标定文件：{input_path}")
        with np.load(input_path, allow_pickle=False) as data:
            camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
            dist_coeffs = np.asarray(data["dist_coeffs"], dtype=np.float64)
            size = tuple(int(value) for value in np.asarray(data["image_size"]).reshape(-1)[:2])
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
        if camera_matrix.shape != (3, 3) or len(size) != 2 or min(size) <= 0:
            raise ValueError("相机标定文件格式无效")
        if not np.all(np.isfinite(camera_matrix)) or not np.all(np.isfinite(dist_coeffs)):
            raise ValueError("相机标定参数包含非有限值")
        return cls(
            input_path.resolve(), camera_matrix, dist_coeffs.reshape(-1, 1), (size[0], size[1]),
            quality_pass, rms_error, mean_error, max_error,
        )

    def matches(self, frame: np.ndarray) -> bool:
        return frame is not None and frame.ndim >= 2 and (int(frame.shape[1]), int(frame.shape[0])) == self.image_size

    @property
    def control_ready(self) -> bool:
        return self.quality_pass is True

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        if not self.matches(frame):
            raise ValueError(f"当前图像尺寸 {frame.shape[1]}x{frame.shape[0]} 与标定尺寸 {self.image_size[0]}x{self.image_size[1]} 不一致")
        return cv2.undistort(frame, self.camera_matrix, self.dist_coeffs)
