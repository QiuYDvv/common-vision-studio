from __future__ import annotations

import cv2
import numpy as np

from .config import VisualizationConfig
from .models import AimingMode, ControlCommand, RingPlan


def _point(point: tuple[float, float]) -> tuple[int, int]:
    return int(round(point[0])), int(round(point[1]))


def draw_aiming_overlay(
    frame: np.ndarray,
    *,
    mode: AimingMode,
    board_corners: np.ndarray | None,
    target_pixel: tuple[float, float] | None,
    laser_pixel: tuple[float, float] | None,
    laser_detected: bool,
    control: ControlCommand,
    ring_plan: RingPlan | None,
    board_confidence: float,
    control_allowed: bool,
    calibration_valid: bool,
    config: VisualizationConfig | None = None,
) -> np.ndarray:
    cfg = config or VisualizationConfig()
    result = frame.copy()
    if not cfg.enabled:
        return result
    if board_corners is not None:
        polygon = np.rint(board_corners).astype(np.int32)
        cv2.polylines(result, [polygon], True, (0, 255, 0), cfg.line_thickness, cv2.LINE_AA)
        for index, point in enumerate(polygon):
            cv2.circle(result, tuple(int(value) for value in point), cfg.point_radius, (0, 255, 0), -1)
            cv2.putText(result, str(index), (int(point[0]) + 6, int(point[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
    if target_pixel is not None:
        target = _point(target_pixel)
        cv2.drawMarker(result, target, (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(result, "TARGET", (target[0] + 8, target[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2, cv2.LINE_AA)
    if laser_pixel is not None:
        laser = _point(laser_pixel)
        color = (255, 0, 255) if laser_detected else (0, 255, 255)
        cv2.circle(result, laser, cfg.point_radius, color, 2, cv2.LINE_AA)
        cv2.putText(result, "LASER" if laser_detected else "LASER_REF", (laser[0] + 8, laser[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    if target_pixel is not None and laser_pixel is not None:
        cv2.arrowedLine(result, _point(laser_pixel), _point(target_pixel), (255, 255, 0), 2, cv2.LINE_AA, tipLength=0.15)
    if cfg.show_text:
        lines = [
            f"mode={mode.value}",
            f"board_conf={board_confidence:.2f}",
            f"error=({control.error_u:.1f}, {control.error_v:.1f}) px",
            f"cmd=({control.pan:.3f}, {control.tilt:.3f})",
            f"allowed={control_allowed} calibrated={calibration_valid}",
        ]
        if ring_plan is not None:
            lines.extend([f"ring={ring_plan.ring_index + 1}/{ring_plan.ring_count}", f"radius={ring_plan.radius_mm:.1f} mm", f"phase={ring_plan.phase:.3f}"])
        for index, line in enumerate(lines):
            cv2.putText(result, line, (14, 28 + index * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    return result
