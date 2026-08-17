"""世界坐标测量调试叠加与鸟瞰图。"""

from __future__ import annotations

import cv2
import numpy as np

from .calibration import CameraCalibration
from .contracts import SpatialMeasurement
from .transforms import RigidTransform


def _project_polyline(
    frame: np.ndarray,
    points_target: np.ndarray,
    camera: CameraCalibration,
    target_to_camera: RigidTransform,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    camera_points = target_to_camera.apply(points_target)
    visible = camera_points[:, 2] > 0.02
    if np.count_nonzero(visible) < 2:
        return
    values = points_target[visible]
    rvec, _ = cv2.Rodrigues(target_to_camera.rotation)
    projected, _ = cv2.projectPoints(values, rvec, target_to_camera.translation, camera.camera_matrix, camera.dist_coeffs)
    projected = projected.reshape(-1, 2)
    width, height = frame.shape[1], frame.shape[0]
    if np.any(np.abs(projected) > max(width, height) * 20):
        return
    cv2.polylines(frame, [np.round(projected).astype(np.int32)], False, color, thickness, cv2.LINE_AA)


def draw_ground_grid(
    frame: np.ndarray,
    camera: CameraCalibration,
    camera_to_target: RigidTransform,
    *,
    forward_m: float = 3.0,
    lateral_m: float = 1.5,
    step_m: float = 0.25,
) -> np.ndarray:
    output = frame.copy()
    target_to_camera = camera_to_target.inverse()
    samples = max(12, int(forward_m / max(step_m, 1e-3)) * 3)
    for lateral in np.arange(-lateral_m, lateral_m + step_m * 0.5, step_m):
        points = np.column_stack((np.linspace(0.05, forward_m, samples), np.full(samples, lateral), np.zeros(samples)))
        _project_polyline(output, points, camera, target_to_camera, (72, 150, 90), 1)
    for forward in np.arange(step_m, forward_m + step_m * 0.5, step_m):
        points = np.column_stack((np.full(samples, forward), np.linspace(-lateral_m, lateral_m, samples), np.zeros(samples)))
        major = abs((forward / step_m) % 4) < 1e-6
        _project_polyline(output, points, camera, target_to_camera, (75, 205, 125) if major else (72, 150, 90), 2 if major else 1)
    return output


def draw_measurement(frame: np.ndarray, measurement: SpatialMeasurement | None) -> np.ndarray:
    output = frame.copy()
    if measurement is None:
        return output
    point = tuple(int(round(value)) for value in measurement.source_pixel)
    color = (70, 220, 130) if measurement.valid else (70, 80, 235)
    cv2.drawMarker(output, point, color, cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
    if measurement.position_m is not None:
        position = measurement.position_m
        label = f"{measurement.target_frame}: X={position.x:.3f} Y={position.y:.3f} Z={position.z:.3f} m"
    elif measurement.bearing_deg is not None:
        label = f"bearing={measurement.bearing_deg:.2f} deg elevation={measurement.elevation_deg or 0.0:.2f} deg"
    else:
        label = measurement.failure_reason or "invalid"
    cv2.putText(output, label[:92], (12, max(28, point[1] - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    return output


def make_birdseye(
    measurement: SpatialMeasurement | None,
    *,
    width: int = 480,
    height: int = 420,
    forward_m: float = 3.0,
    lateral_m: float = 1.5,
) -> np.ndarray:
    image = np.full((height, width, 3), (31, 38, 44), dtype=np.uint8)
    origin = (width // 2, height - 34)
    x_scale = (height - 60) / max(forward_m, 1e-6)
    y_scale = (width - 60) / max(2 * lateral_m, 1e-6)
    for forward in np.arange(0.5, forward_m + 0.01, 0.5):
        y = round(origin[1] - forward * x_scale)
        cv2.line(image, (24, y), (width - 24, y), (62, 74, 80), 1)
        cv2.putText(image, f"{forward:.1f}m", (28, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 165, 172), 1, cv2.LINE_AA)
    cv2.line(image, (origin[0], 18), origin, (100, 170, 190), 2)
    cv2.drawMarker(image, origin, (60, 210, 245), cv2.MARKER_TRIANGLE_UP, 22, 2, cv2.LINE_AA)
    cv2.putText(image, "base", (origin[0] + 12, origin[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (60, 210, 245), 1, cv2.LINE_AA)
    if measurement is not None and measurement.valid and measurement.position_m is not None:
        point = measurement.position_m
        px = round(origin[0] - point.y * y_scale)
        py = round(origin[1] - point.x * x_scale)
        if 0 <= px < width and 0 <= py < height:
            cv2.line(image, origin, (px, py), (72, 190, 245), 1, cv2.LINE_AA)
            cv2.circle(image, (px, py), 7, (70, 220, 130), -1, cv2.LINE_AA)
            cv2.putText(image, f"({point.x:.2f}, {point.y:.2f})", (px + 9, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 235, 220), 1, cv2.LINE_AA)
    return image
