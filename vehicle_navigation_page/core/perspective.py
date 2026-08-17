"""ROI 与地面鸟瞰变换。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import LineDetectorConfig, PerspectiveConfig


@dataclass(frozen=True, slots=True)
class PerspectiveView:
    image: np.ndarray
    matrix: np.ndarray | None
    inverse_matrix: np.ndarray | None
    source_points: np.ndarray | None
    roi_top: int
    perspective_valid: bool
    metric_valid: bool


class PerspectiveMapper:
    def __init__(self, perspective: PerspectiveConfig, line: LineDetectorConfig) -> None:
        self.config = perspective
        self.line_config = line

    def apply(self, frame: np.ndarray) -> PerspectiveView:
        height, width = frame.shape[:2]
        if not self.config.enabled:
            roi_top = min(height - 1, max(0, round(height * self.line_config.roi_top_ratio)))
            return PerspectiveView(
                image=frame[roi_top:].copy(), matrix=None, inverse_matrix=None,
                source_points=None, roi_top=roi_top, perspective_valid=False,
                metric_valid=False,
            )

        source = np.asarray(
            [(x * (width - 1), y * (height - 1)) for x, y in self.config.source_points_norm],
            dtype=np.float32,
        )
        margin = float(self.config.destination_margin_ratio * width)
        destination = np.asarray(
            [(margin, 0.0), (width - 1 - margin, 0.0), (width - 1 - margin, height - 1.0), (margin, height - 1.0)],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(source, destination)
        inverse = cv2.getPerspectiveTransform(destination, source)
        valid = bool(np.all(np.isfinite(matrix)) and abs(float(np.linalg.det(matrix))) > 1e-10)
        image = cv2.warpPerspective(frame, matrix, (width, height)) if valid else frame.copy()
        return PerspectiveView(
            image=image, matrix=matrix if valid else None, inverse_matrix=inverse if valid else None,
            source_points=source, roi_top=0, perspective_valid=valid,
            metric_valid=valid and self.config.metric_valid,
        )
