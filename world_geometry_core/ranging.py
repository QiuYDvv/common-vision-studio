"""已知物理尺寸目标的低精度针孔测距。"""

from __future__ import annotations

import math

import numpy as np

from .calibration import CameraCalibration
from .contracts import Point3D, SpatialMeasurement
from .transforms import RigidTransform


def estimate_known_size_range(
    camera: CameraCalibration,
    bbox: tuple[float, float, float, float],
    *,
    physical_width_m: float | None = None,
    physical_height_m: float | None = None,
    pixel_space: str = "pixel_raw",
    camera_to_target: RigidTransform | None = None,
    pixel_sigma: float = 1.0,
) -> SpatialMeasurement:
    x_min, y_min, x_max, y_max = (float(value) for value in bbox)
    width_px, height_px = x_max - x_min, y_max - y_min
    center = ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)
    if width_px <= 1 or height_px <= 1:
        return SpatialMeasurement.invalid(center, reason="invalid_bbox", method="known_size_approx", pixel_space=pixel_space)
    estimates: list[tuple[float, float]] = []
    if physical_width_m is not None and physical_width_m > 0:
        estimates.append((float(camera.camera_matrix[0, 0]) * float(physical_width_m) / width_px, width_px))
    if physical_height_m is not None and physical_height_m > 0:
        estimates.append((float(camera.camera_matrix[1, 1]) * float(physical_height_m) / height_px, height_px))
    if not estimates:
        return SpatialMeasurement.invalid(center, reason="physical_size_missing", method="known_size_approx", pixel_space=pixel_space)
    depth = float(np.median([value for value, _ in estimates]))
    ray = camera.camera_ray(center, pixel_space=pixel_space)
    if ray[2] <= 1e-8:
        return SpatialMeasurement.invalid(center, reason="ray_not_forward", method="known_size_approx", pixel_space=pixel_space)
    point_camera = ray * (depth / float(ray[2]))
    range_m = float(np.linalg.norm(point_camera))
    rectified = camera.undistort_points(np.asarray([center], dtype=np.float64))[0] if pixel_space == "pixel_raw" else np.asarray(center)
    target_point = None if camera_to_target is None else camera_to_target.apply(point_camera)
    if target_point is None:
        bearing = math.degrees(math.atan2(float(point_camera[0]), float(point_camera[2])))
        elevation = math.degrees(math.atan2(float(-point_camera[1]), math.hypot(float(point_camera[0]), float(point_camera[2]))))
        target_frame = "camera"
    else:
        delta = target_point - camera_to_target.translation
        bearing = math.degrees(math.atan2(float(delta[1]), float(delta[0])))
        elevation = math.degrees(math.atan2(float(delta[2]), max(float(np.linalg.norm(delta[:2])), 1e-12)))
        target_frame = camera_to_target.target_frame
    sigma_depth = float(np.mean([value / extent * max(pixel_sigma, 0.0) for value, extent in estimates]))
    return SpatialMeasurement(
        valid=True, method="known_size_approx", source_pixel=center, pixel_space=pixel_space,
        rectified_pixel=(float(rectified[0]), float(rectified[1])), target_frame=target_frame,
        position_m=None if target_point is None else Point3D(*target_point),
        position_camera_m=Point3D(*point_camera), distance_m=range_m,
        horizontal_distance_m=float(np.linalg.norm(target_point[:2])) if target_point is not None else None,
        bearing_deg=bearing, elevation_deg=elevation, calibration_id=camera.calibration_id,
        quality={"precision": "low", "estimated_depth_sigma_m": round(sigma_depth, 6)},
        attributes={
            "depth_z_m": round(depth, 6), "bbox": [x_min, y_min, x_max, y_max],
            "physical_width_m": physical_width_m, "physical_height_m": physical_height_m,
            "warning": "边界框尺寸测距受目标旋转、遮挡和框松紧影响",
        },
    )
