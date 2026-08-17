"""AprilTag 和 ArUco 标志识别。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..contracts import RecognitionContext, TargetObservation
from ..geometry import bbox_from_points, center_from_points, estimate_square_pose
from ..interfaces import BaseRecognizer, RecognizerCapabilities


@dataclass(slots=True)
class FiducialSettings:
    aruco_dictionary: str = "DICT_4X4_50"
    apriltag_dictionary: str = "DICT_APRILTAG_36h11"
    marker_size_m: float = 0.05
    enable_aruco: bool = True
    enable_apriltag: bool = True


class FiducialRecognizer(BaseRecognizer):
    name = "fiducial"
    capabilities = RecognizerCapabilities(pose=True, distance=True)

    def __init__(self, settings: FiducialSettings | None = None) -> None:
        self.settings = settings or FiducialSettings()
        self._detectors: list[tuple[str, str, Any]] = []
        self._error: str | None = None
        self._build_detectors()

    def _build_detectors(self) -> None:
        self._detectors.clear()
        if not hasattr(cv2, "aruco"):
            self._error = "当前 OpenCV 未包含 aruco 模块"
            return
        for family, enabled, dictionary_name in (
            ("aruco", self.settings.enable_aruco, self.settings.aruco_dictionary),
            ("apriltag", self.settings.enable_apriltag, self.settings.apriltag_dictionary),
        ):
            if not enabled:
                continue
            dictionary_id = getattr(cv2.aruco, dictionary_name, None)
            if dictionary_id is None:
                self._error = f"OpenCV 不支持字典 {dictionary_name}"
                continue
            dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
            parameters = cv2.aruco.DetectorParameters()
            detector = cv2.aruco.ArucoDetector(dictionary, parameters)
            self._detectors.append((family, dictionary_name, detector))
        if self._detectors:
            self._error = None

    def recognize(self, frame: np.ndarray, context: RecognitionContext) -> list[TargetObservation]:
        targets: list[TargetObservation] = []
        for family, dictionary_name, detector in self._detectors:
            corners_values, ids, _ = detector.detectMarkers(frame)
            if ids is None:
                continue
            for corners, marker_id in zip(corners_values, np.asarray(ids).reshape(-1)):
                points = np.asarray(corners, dtype=np.float64).reshape(4, 2)
                pose = estimate_square_pose(points, self.settings.marker_size_m, context.camera_matrix, context.dist_coeffs)
                targets.append(TargetObservation(
                    category=family,
                    center=center_from_points(points),
                    bbox=bbox_from_points(points),
                    confidence=1.0,
                    pose=pose,
                    distance_m=None if pose is None else pose.distance_m,
                    timestamp=context.timestamp,
                    recognizer=self.name,
                    attributes={
                        "marker_id": int(marker_id),
                        "dictionary": dictionary_name,
                        "corners": points.round(3).tolist(),
                        "physical_size_m": self.settings.marker_size_m,
                        "confidence_kind": "decoded_marker",
                    },
                ))
        return targets

    def health(self) -> dict[str, Any]:
        return {
            "ok": self._error is None,
            "error": self._error,
            "dictionaries": [dictionary for _, dictionary, _ in self._detectors],
            "marker_size_m": self.settings.marker_size_m,
        }
