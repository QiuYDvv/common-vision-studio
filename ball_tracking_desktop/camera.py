"""Direct OpenCV camera input and cached lens-undistortion maps."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from camera_capture_page.app import CameraCaptureService, CaptureSettings

from .config import CameraConfig, resolve_path


@dataclass(frozen=True, slots=True)
class CameraFrame:
    image: np.ndarray
    frame_id: int
    captured_monotonic: float


class CameraSource:
    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self.service = CameraCaptureService(
            CaptureSettings(
                camera_backend=config.backend,
                camera_index=config.index,
                width=config.width,
                height=config.height,
                fps=float(config.fps),
            ),
            synthetic=config.synthetic,
        )
        self._last_frame_id: int | None = None
        self._map_shape: tuple[int, int] | None = None
        self._map_x: np.ndarray | None = None
        self._map_y: np.ndarray | None = None
        self._camera_matrix: np.ndarray | None = None
        self._dist_coeffs: np.ndarray | None = None
        self._calibration_size: tuple[int, int] | None = None
        self.calibration_loaded = False
        self.calibration_quality_pass: bool | None = None
        self.last_error: str | None = None
        self._load_calibration()

    def _load_calibration(self) -> None:
        path = resolve_path(self.config.calibration_path)
        if not path.is_file():
            if self.config.require_calibration:
                raise FileNotFoundError(f"camera calibration not found: {path}")
            return
        try:
            with np.load(path, allow_pickle=False) as values:
                self._camera_matrix = np.asarray(values["camera_matrix"], dtype=np.float64)
                self._dist_coeffs = np.asarray(values["dist_coeffs"], dtype=np.float64)
                size = np.asarray(values["image_size"]).reshape(-1)
                self._calibration_size = (int(size[0]), int(size[1])) if len(size) >= 2 else None
                self.calibration_quality_pass = (
                    bool(np.asarray(values["quality_pass"]).item())
                    if "quality_pass" in values.files else None
                )
        except (KeyError, OSError, ValueError) as exc:
            raise ValueError(f"unable to read camera calibration: {path}") from exc
        if self.config.require_calibration and self.calibration_quality_pass is not True:
            reason = "failed quality checks" if self.calibration_quality_pass is False else "has no quality report"
            raise ValueError(f"camera calibration {reason}: {path}")
        self.calibration_loaded = True

    def open(self) -> None:
        if not self.service.running:
            self._last_frame_id = None
            self.service.start()

    def close(self) -> None:
        self.service.stop()
        self._last_frame_id = None

    def wait_for_frame(self, timeout: float = 0.25) -> CameraFrame | None:
        self.open()
        packet = self.service.wait_for_frame(self._last_frame_id, timeout=timeout)
        if packet is None:
            status = self.service.status()
            self.last_error = status.get("camera_error") or "等待摄像头画面超时"
            return None
        frame_id, captured_monotonic, image = packet
        self._last_frame_id = frame_id
        self.last_error = None
        return CameraFrame(image, frame_id, captured_monotonic)

    def read(self) -> CameraFrame | None:
        """Compatibility alias for callers that do not need an explicit timeout."""
        return self.wait_for_frame()

    def status(self) -> dict[str, object]:
        return self.service.status()

    def _maps_for(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        height, width = shape
        if self._map_shape == (width, height) and self._map_x is not None and self._map_y is not None:
            return self._map_x, self._map_y
        if self._camera_matrix is None or self._dist_coeffs is None:
            raise RuntimeError("camera calibration is not loaded")
        matrix = self._camera_matrix.copy()
        calibration_size = self._calibration_size
        if calibration_size and calibration_size != (width, height):
            if not self.config.allow_calibration_scale:
                raise ValueError(
                    f"camera resolution {(width, height)} does not match calibration {calibration_size}"
                )
            scale_x = width / calibration_size[0]
            scale_y = height / calibration_size[1]
            matrix[0, 0] *= scale_x
            matrix[1, 1] *= scale_y
            matrix[0, 2] *= scale_x
            matrix[1, 2] *= scale_y
        new_matrix, _ = cv2.getOptimalNewCameraMatrix(
            matrix, self._dist_coeffs, (width, height), 0.0, (width, height)
        )
        self._map_x, self._map_y = cv2.initUndistortRectifyMap(
            matrix, self._dist_coeffs, None, new_matrix, (width, height), cv2.CV_16SC2
        )
        self._map_shape = (width, height)
        return self._map_x, self._map_y

    def undistort(self, image: np.ndarray) -> np.ndarray:
        if not self.calibration_loaded:
            if self.config.require_calibration:
                raise RuntimeError("camera calibration is required")
            return image.copy()
        height, width = image.shape[:2]
        map_x, map_y = self._maps_for((height, width))
        return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)


__all__ = ["CameraFrame", "CameraSource"]
