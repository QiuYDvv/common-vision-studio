from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from aiming_target_page.core import (
    AimingMode,
    AimingVisionConfig,
    AimingVisionPipeline,
    AimingVisionResult,
    CameraCalibrationModel,
    LaserReferenceModel,
)
from vision_core.preprocess import preprocess_image

from .config import AppConfig, PreprocessConfig


@dataclass(slots=True)
class FrameResult:
    raw_frame: np.ndarray
    undistorted_frame: np.ndarray
    preprocessed_frame: np.ndarray
    mask: np.ndarray | None
    overlay_frame: np.ndarray
    vision: AimingVisionResult | None
    calibration_valid: bool
    calibration_error: str | None
    processing_ms: float
    error: str | None = None


class A4VisionPipeline:
    """将设备标定、预处理和现有 A4 视觉核心串成一条单帧流水线。"""

    def __init__(self, config: AppConfig) -> None:
        config.validate()
        self.config = config
        self.calibration: CameraCalibrationModel | None = None
        self.calibration_error: str | None = None
        self.laser_reference = LaserReferenceModel()
        self.laser_reference_error: str | None = None
        self._last_shape: tuple[int, int] | None = None
        self._load_profiles()
        vision_config = AimingVisionConfig()
        vision_config.default_mode = config.mode
        vision_config.laser_detector.enabled = config.laser_detection_enabled
        vision_config.allow_reference_fallback = config.allow_reference_fallback
        vision_config.require_fresh_target = config.require_fresh_target
        self.vision = AimingVisionPipeline(vision_config, laser_reference=self.laser_reference)

    def _load_profiles(self) -> None:
        calibration_path = Path(self.config.calibration_path)
        if calibration_path.exists():
            try:
                self.calibration = CameraCalibrationModel.load(calibration_path)
            except (OSError, KeyError, ValueError) as exc:
                self.calibration_error = str(exc)
        else:
            self.calibration_error = f"未找到相机标定文件：{calibration_path}"

        reference_path = Path(self.config.laser_reference_path)
        if reference_path.exists():
            try:
                self.laser_reference = LaserReferenceModel.load(reference_path)
            except (OSError, KeyError, ValueError, IndexError) as exc:
                self.laser_reference_error = str(exc)

    def reset(self) -> None:
        self.vision.reset()
        self._last_shape = None

    def process(self, frame: np.ndarray, *, now: float | None = None) -> FrameResult:
        started = time.perf_counter()
        self._validate_frame(frame)
        if self._last_shape != (frame.shape[1], frame.shape[0]):
            self.reset()
            self._last_shape = (frame.shape[1], frame.shape[0])

        undistorted, calibrated = self._undistort(frame)
        preprocessed = self._preprocess(undistorted, self.config.preprocess)
        control_calibration_valid = calibrated or self.config.allow_uncalibrated_control
        vision = self.vision.process(
            preprocessed,
            now=now,
            mode=AimingMode(self.config.mode),
            calibration_valid=control_calibration_valid,
        )
        raw_detection = vision.debug.get("raw_detection") if isinstance(vision.debug, dict) else None
        mask = None if raw_detection is None else raw_detection.mask
        elapsed = (time.perf_counter() - started) * 1000.0
        return FrameResult(
            raw_frame=frame,
            undistorted_frame=undistorted,
            preprocessed_frame=preprocessed,
            mask=mask,
            overlay_frame=vision.processed_frame,
            vision=vision,
            calibration_valid=calibrated,
            calibration_error=self.calibration_error,
            processing_ms=elapsed,
        )

    def _undistort(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.calibration is None:
            return frame.copy(), False
        if not self.calibration.matches(frame):
            return frame.copy(), False
        return self.calibration.undistort(frame), self.calibration.control_ready

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if frame is None or frame.size == 0 or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("输入必须是非空 BGR uint8 图像")

    @classmethod
    def _preprocess(cls, frame: np.ndarray, settings: PreprocessConfig) -> np.ndarray:
        settings.validate()
        return preprocess_image(
            frame,
            roi_enabled=settings.roi_enabled,
            roi_x=settings.roi_x,
            roi_y=settings.roi_y,
            roi_width=settings.roi_width,
            roi_height=settings.roi_height,
            background_mode="gaussian" if settings.background_enabled else "none",
            background_sigma=settings.background_sigma,
            background_offset=settings.background_offset,
            gamma=settings.gamma if settings.gamma_enabled else None,
            clahe=(settings.clahe_clip_limit, settings.clahe_grid_size) if settings.clahe_enabled else None,
            preserve_canvas=True,
        ).frame

    @staticmethod
    def _background_correct(image: np.ndarray, sigma: float, offset: float) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        luminance = lab[:, :, 0].astype(np.float32)
        estimate = cv2.GaussianBlur(luminance, (0, 0), sigma)
        corrected = luminance - estimate + float(estimate.mean()) + offset
        lab[:, :, 0] = np.clip(corrected, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
