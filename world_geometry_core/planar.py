"""地面单应性、相机射线和像素到平面坐标。"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .calibration import CameraCalibration
from .contracts import Point3D, SpatialMeasurement
from .profiles import GroundHomographyCalibration
from .transforms import RigidTransform


def estimate_ground_homography(
    rectified_pixels: np.ndarray,
    plane_points_m: np.ndarray,
    *,
    target_frame: str = "base",
    ransac_threshold_m: float = 0.02,
) -> GroundHomographyCalibration:
    image = np.asarray(rectified_pixels, dtype=np.float64).reshape(-1, 2)
    plane = np.asarray(plane_points_m, dtype=np.float64).reshape(-1, 2)
    if len(image) != len(plane) or len(image) < 4:
        raise ValueError("单应性至少需要四组一一对应的点")
    if not np.all(np.isfinite(image)) or not np.all(np.isfinite(plane)):
        raise ValueError("单应性点包含非有限值")
    method = cv2.RANSAC if len(image) > 4 else 0
    matrix, mask = cv2.findHomography(image, plane, method, ransac_threshold_m)
    if matrix is None or not np.all(np.isfinite(matrix)) or abs(float(np.linalg.det(matrix))) < 1e-12:
        raise ValueError("不能从当前点计算有效单应性")
    inverse = np.linalg.inv(matrix)
    projected = cv2.perspectiveTransform(image.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    errors = np.linalg.norm(projected - plane, axis=1)
    condition = max(float(np.linalg.cond(matrix)), float(np.linalg.cond(inverse)))
    if not np.isfinite(condition) or condition > 1e12:
        raise ValueError("单应矩阵病态，请扩大标定点覆盖范围")
    return GroundHomographyCalibration(
        pixel_to_plane=matrix,
        plane_to_pixel=inverse,
        target_frame=target_frame,
        rms_error_m=float(np.sqrt(np.mean(np.square(errors)))),
        max_error_m=float(np.max(errors)),
        inlier_count=int(np.count_nonzero(mask)) if mask is not None else len(image),
        point_count=len(image),
        condition_number=condition,
    )


def ground_homography_from_extrinsics(
    camera: CameraCalibration,
    camera_to_target: RigidTransform,
) -> GroundHomographyCalibration:
    """由 T_target_camera 推导去畸变像素到 target 的 Z=0 平面单应性。"""
    target_to_camera = camera_to_target.inverse()
    rotation, translation = target_to_camera.rotation, target_to_camera.translation
    plane_to_pixel = camera.camera_matrix @ np.column_stack((rotation[:, 0], rotation[:, 1], translation))
    if abs(float(np.linalg.det(plane_to_pixel))) < 1e-12:
        raise ValueError("安装外参不能生成有效地面单应性")
    pixel_to_plane = np.linalg.inv(plane_to_pixel)
    condition = max(float(np.linalg.cond(pixel_to_plane)), float(np.linalg.cond(plane_to_pixel)))
    return GroundHomographyCalibration(
        pixel_to_plane, plane_to_pixel,
        target_frame=camera_to_target.target_frame,
        condition_number=condition,
    )


def _rectified_pixel(camera: CameraCalibration, pixel: tuple[float, float], pixel_space: str) -> np.ndarray:
    if pixel_space == "pixel_raw":
        return camera.undistort_points(np.asarray([pixel], dtype=np.float64))[0]
    if pixel_space == "pixel_rectified":
        return np.asarray(pixel, dtype=np.float64)
    raise ValueError("pixel_space 必须是 pixel_raw 或 pixel_rectified")


def measure_ground_pixel(
    camera: CameraCalibration,
    pixel: tuple[float, float],
    *,
    pixel_space: str = "pixel_raw",
    camera_to_target: RigidTransform | None = None,
    homography: GroundHomographyCalibration | None = None,
    plane_z_m: float = 0.0,
    minimum_downward_component: float = 1e-5,
) -> SpatialMeasurement:
    source = (float(pixel[0]), float(pixel[1]))
    rectified = _rectified_pixel(camera, source, pixel_space)
    ray_camera = camera.camera_ray(source if pixel_space == "pixel_raw" else tuple(rectified), pixel_space=pixel_space)
    camera_bearing = math.degrees(math.atan2(float(ray_camera[0]), float(ray_camera[2])))
    camera_elevation = math.degrees(math.atan2(float(-ray_camera[1]), math.hypot(float(ray_camera[0]), float(ray_camera[2]))))

    if camera_to_target is not None:
        origin = camera_to_target.translation
        direction = camera_to_target.rotation @ ray_camera
        denominator = float(direction[2])
        if abs(denominator) <= minimum_downward_component:
            return SpatialMeasurement.invalid(
                source, reason="ray_parallel_to_plane", method="ground_ray_intersection",
                pixel_space=pixel_space, target_frame=camera_to_target.target_frame,
                calibration_id=camera.calibration_id,
                quality={"ray_vertical_component": round(denominator, 8)},
            )
        distance = (float(plane_z_m) - float(origin[2])) / denominator
        if distance <= 0:
            return SpatialMeasurement.invalid(
                source, reason="plane_intersection_behind_camera", method="ground_ray_intersection",
                pixel_space=pixel_space, target_frame=camera_to_target.target_frame,
                calibration_id=camera.calibration_id,
            )
        target_point = origin + distance * direction
        camera_point = distance * ray_camera
        horizontal = float(np.linalg.norm(target_point[:2] - origin[:2]))
        bearing = math.degrees(math.atan2(float(target_point[1] - origin[1]), float(target_point[0] - origin[0])))
        elevation = math.degrees(math.atan2(float(target_point[2] - origin[2]), max(horizontal, 1e-12)))
        return SpatialMeasurement(
            valid=True, method="ground_ray_intersection", source_pixel=source, pixel_space=pixel_space,
            rectified_pixel=(float(rectified[0]), float(rectified[1])), target_frame=camera_to_target.target_frame,
            position_m=Point3D(*target_point), position_camera_m=Point3D(*camera_point),
            distance_m=float(distance), horizontal_distance_m=horizontal,
            bearing_deg=bearing, elevation_deg=elevation, calibration_id=camera.calibration_id,
            quality={"ray_vertical_component": round(denominator, 8)},
            attributes={"plane_z_m": float(plane_z_m)},
        )

    if homography is not None:
        point = cv2.perspectiveTransform(rectified.reshape(1, 1, 2), homography.pixel_to_plane).reshape(2)
        horizontal = float(np.linalg.norm(point))
        return SpatialMeasurement(
            valid=True, method="ground_homography", source_pixel=source, pixel_space=pixel_space,
            rectified_pixel=(float(rectified[0]), float(rectified[1])), target_frame=homography.target_frame,
            position_m=Point3D(float(point[0]), float(point[1]), float(plane_z_m)),
            distance_m=horizontal, horizontal_distance_m=horizontal,
            bearing_deg=math.degrees(math.atan2(float(point[1]), float(point[0]))),
            elevation_deg=None, calibration_id=camera.calibration_id,
            quality={
                "rms_error_m": homography.rms_error_m,
                "condition_number": homography.condition_number,
                "distance_kind": "target_origin_horizontal",
            },
        )

    return SpatialMeasurement(
        valid=True, method="bearing_only", source_pixel=source, pixel_space=pixel_space,
        rectified_pixel=(float(rectified[0]), float(rectified[1])), target_frame="camera",
        bearing_deg=camera_bearing, elevation_deg=camera_elevation,
        calibration_id=camera.calibration_id,
        attributes={"position_unavailable_reason": "ground_calibration_missing"},
    )
