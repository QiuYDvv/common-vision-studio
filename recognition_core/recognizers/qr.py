"""OpenCV QR Code 识别。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..contracts import RecognitionContext, TargetObservation
from ..geometry import bbox_from_points, center_from_points, estimate_square_pose
from ..interfaces import BaseRecognizer, RecognizerCapabilities


@dataclass(slots=True)
class QRSettings:
    physical_size_m: float = 0.0


class QRRecognizer(BaseRecognizer):
    name = "qr"
    capabilities = RecognizerCapabilities(pose=True, distance=True)

    def __init__(self, settings: QRSettings | None = None) -> None:
        self.settings = settings or QRSettings()
        self.detector = cv2.QRCodeDetector()

    def _target(self, payload: str, corners: np.ndarray, context: RecognitionContext) -> TargetObservation:
        points = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        pose = estimate_square_pose(points, self.settings.physical_size_m, context.camera_matrix, context.dist_coeffs)
        return TargetObservation(
            category="qr",
            center=center_from_points(points),
            bbox=bbox_from_points(points),
            confidence=1.0 if payload else 0.72,
            pose=pose,
            distance_m=None if pose is None else pose.distance_m,
            timestamp=context.timestamp,
            recognizer=self.name,
            attributes={
                "payload": payload,
                "decoded": bool(payload),
                "corners": points.round(3).tolist(),
                "physical_size_m": self.settings.physical_size_m or None,
                "confidence_kind": "decoded_symbol" if payload else "detected_quadrilateral",
            },
        )

    def recognize(self, frame: np.ndarray, context: RecognitionContext) -> list[TargetObservation]:
        targets: list[TargetObservation] = []
        try:
            success, decoded, points, _ = self.detector.detectAndDecodeMulti(frame)
        except (AttributeError, cv2.error):
            success, decoded, points = False, (), None
        if success and points is not None:
            for payload, corners in zip(decoded, np.asarray(points)):
                targets.append(self._target(str(payload), corners, context))
            return targets
        payload, corners, _ = self.detector.detectAndDecode(frame)
        if corners is not None and np.asarray(corners).size == 8:
            targets.append(self._target(str(payload), corners, context))
        return targets

    def health(self) -> dict[str, Any]:
        return {"ok": True, "physical_size_m": self.settings.physical_size_m or None}
