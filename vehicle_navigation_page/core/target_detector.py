"""复用通用识别契约的低频二维码和定位标记检测。"""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from recognition_core import RecognitionContext, TargetObservation
from recognition_core.geometry import CameraCalibration
from recognition_core.recognizers.fiducial import FiducialRecognizer, FiducialSettings
from recognition_core.recognizers.qr import QRRecognizer, QRSettings

from .config import TargetConfig
from .contracts import TargetEstimate

LOGGER = logging.getLogger(__name__)


class VehicleTargetDetector:
    def __init__(self, config: TargetConfig, calibration_path: str | Path | None = None) -> None:
        self.config = config
        self.fiducial = FiducialRecognizer(FiducialSettings(marker_size_m=config.marker_size_m))
        self.qr = QRRecognizer(QRSettings(physical_size_m=config.qr_size_m))
        self.calibration: CameraCalibration | None = None
        self.calibration_error: str | None = None
        if calibration_path is not None:
            try:
                self.calibration = CameraCalibration.load(calibration_path)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                self.calibration_error = str(exc)

    @staticmethod
    def _target_id(target: TargetObservation) -> str:
        marker = target.attributes.get("marker_id")
        dictionary = target.attributes.get("dictionary")
        if marker is not None and dictionary:
            return f"{target.category}:{dictionary}:{marker}"
        payload = str(target.attributes.get("payload") or "")
        if payload:
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
            return f"qr:{digest}"
        return f"{target.category}:{round(target.center.x)}:{round(target.center.y)}"

    def detect(self, frame: np.ndarray, frame_id: int, timestamp: float) -> TargetEstimate:
        if not self.config.enabled:
            return TargetEstimate()
        calibration = self.calibration if self.calibration is not None and self.calibration.matches(frame) else None
        context = RecognitionContext(
            frame_id=frame_id,
            timestamp=timestamp,
            monotonic_timestamp=timestamp,
            camera_matrix=None if calibration is None else calibration.camera_matrix,
            dist_coeffs=None if calibration is None else calibration.dist_coeffs,
        )
        targets: list[TargetObservation] = []
        for recognizer in (self.fiducial, self.qr):
            try:
                targets.extend(recognizer.recognize(frame, context))
            except Exception:
                LOGGER.debug("navigation_target_recognizer_failed", exc_info=True)
                continue
        if not targets:
            return TargetEstimate()
        target = max(targets, key=lambda item: item.confidence)
        if calibration is not None:
            fx = float(calibration.camera_matrix[0, 0])
            cx = float(calibration.camera_matrix[0, 2])
            bearing = math.atan2(cx - target.center.x, fx)
        else:
            normalized = (frame.shape[1] / 2.0 - target.center.x) / max(1.0, frame.shape[1] / 2.0)
            bearing = normalized * math.radians(self.config.horizontal_fov_deg / 2.0)
        box = target.bbox
        return TargetEstimate(
            detected=True,
            target_id=self._target_id(target),
            category=target.category,
            confidence=target.confidence,
            bearing_rad=bearing,
            distance_m=target.distance_m,
            bbox=(box.x_min, box.y_min, box.x_max, box.y_max),
        )

    def health(self) -> dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "calibration_available": self.calibration is not None,
            "calibration_error": self.calibration_error,
            "fiducial": self.fiducial.health(),
            "qr": self.qr.health(),
        }
