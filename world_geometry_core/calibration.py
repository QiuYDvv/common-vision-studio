"""相机内参、畸变矫正与像素射线。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class CameraCalibration:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    lens_model: str = "pinhole"
    source_path: Path | None = None
    quality: dict[str, float] = field(default_factory=dict)
    _map_cache: tuple[np.ndarray, np.ndarray] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.camera_matrix = np.asarray(self.camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1, 1)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        if self.lens_model not in {"pinhole", "fisheye"}:
            raise ValueError("lens_model 必须是 pinhole 或 fisheye")
        if min(self.image_size) <= 0 or not np.all(np.isfinite(self.camera_matrix)) or not np.all(np.isfinite(self.dist_coeffs)):
            raise ValueError("相机标定参数无效")
        if self.camera_matrix[0, 0] <= 0 or self.camera_matrix[1, 1] <= 0:
            raise ValueError("相机焦距必须大于 0")

    @classmethod
    def load_npz(cls, path: str | Path) -> CameraCalibration:
        input_path = Path(path)
        if not input_path.is_file():
            raise FileNotFoundError(f"找不到相机标定文件：{input_path}")
        with np.load(input_path, allow_pickle=False) as data:
            matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
            distortion = np.asarray(data["dist_coeffs"], dtype=np.float64)
            size_values = np.asarray(data["image_size"]).reshape(-1)
            lens_model = str(np.asarray(data["lens_model"]).item()) if "lens_model" in data else "pinhole"
            quality = {}
            for source, target in (
                ("rms_error", "rms_error_px"),
                ("mean_reprojection_error", "mean_reprojection_error_px"),
                ("max_reprojection_error", "max_reprojection_error_px"),
            ):
                if source in data:
                    quality[target] = float(np.asarray(data[source]).reshape(-1)[0])
        if len(size_values) < 2:
            raise ValueError("相机标定文件缺少 image_size")
        return cls(matrix, distortion, (int(size_values[0]), int(size_values[1])), lens_model, input_path.resolve(), quality)

    @property
    def calibration_id(self) -> str:
        digest = hashlib.sha256()
        digest.update(np.asarray(self.image_size, dtype=np.int32).tobytes())
        digest.update(self.camera_matrix.tobytes())
        digest.update(self.dist_coeffs.tobytes())
        digest.update(self.lens_model.encode("ascii"))
        return f"camera-{self.image_size[0]}x{self.image_size[1]}-{digest.hexdigest()[:12]}"

    def matches_size(self, image_or_size: np.ndarray | tuple[int, int]) -> bool:
        if isinstance(image_or_size, tuple):
            size = (int(image_or_size[0]), int(image_or_size[1]))
        else:
            if image_or_size.ndim < 2:
                return False
            size = (int(image_or_size.shape[1]), int(image_or_size.shape[0]))
        return size == self.image_size

    def undistort_points(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        if self.lens_model == "fisheye":
            result = cv2.fisheye.undistortPoints(values, self.camera_matrix, self.dist_coeffs, P=self.camera_matrix)
        else:
            result = cv2.undistortPoints(values, self.camera_matrix, self.dist_coeffs, P=self.camera_matrix)
        return result.reshape(-1, 2)

    def camera_ray(self, pixel: tuple[float, float], *, pixel_space: str = "pixel_raw") -> np.ndarray:
        if pixel_space == "pixel_raw":
            point = self.undistort_points(np.asarray([pixel], dtype=np.float64))[0]
        elif pixel_space == "pixel_rectified":
            point = np.asarray(pixel, dtype=np.float64)
        else:
            raise ValueError("pixel_space 必须是 pixel_raw 或 pixel_rectified")
        ray = np.linalg.inv(self.camera_matrix) @ np.asarray([point[0], point[1], 1.0], dtype=np.float64)
        norm = float(np.linalg.norm(ray))
        if norm <= 1e-12 or not np.all(np.isfinite(ray)):
            raise ValueError("像素不能生成有效相机射线")
        return ray / norm

    def undistort_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.matches_size(frame):
            raise ValueError(
                f"当前图像尺寸 {frame.shape[1]}x{frame.shape[0]} 与标定尺寸 {self.image_size[0]}x{self.image_size[1]} 不一致"
            )
        if self._map_cache is None:
            if self.lens_model == "fisheye":
                self._map_cache = cv2.fisheye.initUndistortRectifyMap(
                    self.camera_matrix, self.dist_coeffs, np.eye(3), self.camera_matrix,
                    self.image_size, cv2.CV_32FC1,
                )
            else:
                self._map_cache = cv2.initUndistortRectifyMap(
                    self.camera_matrix, self.dist_coeffs, None, self.camera_matrix,
                    self.image_size, cv2.CV_32FC1,
                )
        return cv2.remap(frame, self._map_cache[0], self._map_cache[1], cv2.INTER_LINEAR)

    def status(self) -> dict[str, Any]:
        return {
            "available": True,
            "calibration_id": self.calibration_id,
            "image_size": list(self.image_size),
            "lens_model": self.lens_model,
            "source_path": None if self.source_path is None else str(self.source_path),
            "camera_matrix": self.camera_matrix.round(8).tolist(),
            "dist_coeffs": self.dist_coeffs.reshape(-1).round(10).tolist(),
            "quality": {name: round(value, 6) for name, value in self.quality.items()},
        }
