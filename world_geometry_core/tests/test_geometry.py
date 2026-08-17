from __future__ import annotations

import math

import cv2
import numpy as np

from world_geometry_core import (
    CameraCalibration,
    RigidTransform,
    WorldCalibrationProfile,
    estimate_ground_homography,
    estimate_known_size_range,
    estimate_pose,
    measure_ground_pixel,
    square_object_points,
)


def make_camera(width: int = 640, height: int = 480) -> CameraCalibration:
    return CameraCalibration(
        np.asarray([[800.0, 0.0, width / 2], [0.0, 800.0, height / 2], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        (width, height),
    )


def pitched_camera_to_base(height_m: float = 1.0, pitch_deg: float = 45.0) -> RigidTransform:
    angle = math.radians(pitch_deg)
    camera_x = np.asarray([0.0, -1.0, 0.0])
    camera_z = np.asarray([math.cos(angle), 0.0, -math.sin(angle)])
    camera_y = np.cross(camera_z, camera_x)
    rotation = np.column_stack((camera_x, camera_y, camera_z))
    return RigidTransform("camera", "base", rotation, np.asarray([0.0, 0.0, height_m]))


def test_rigid_transform_inverse_and_compose_roundtrip() -> None:
    transform = pitched_camera_to_base()
    point = np.asarray([0.2, -0.1, 2.0])
    recovered = transform.inverse().apply(transform.apply(point))
    assert np.allclose(recovered, point, atol=1e-9)
    identity = transform.compose(transform.inverse())
    assert identity.source_frame == identity.target_frame == "base"
    assert np.allclose(identity.matrix, np.eye(4), atol=1e-9)


def test_camera_calibration_rectification_and_profile_roundtrip(tmp_path) -> None:
    camera = make_camera()
    points = np.asarray([[10.0, 20.0], [320.0, 240.0]])
    assert np.allclose(camera.undistort_points(points), points)
    profile = WorldCalibrationProfile(camera, camera_to_target=pitched_camera_to_base())
    path = profile.save(tmp_path / "profile.json")
    loaded = WorldCalibrationProfile.load(path)
    assert loaded.profile_id == profile.profile_id
    assert loaded.camera.calibration_id == camera.calibration_id
    assert np.allclose(loaded.camera_to_target.matrix, profile.camera_to_target.matrix)
    assert loaded.status()["mount_angles"]["downward_pitch_deg"] == pytest_approx(45.0, 1e-6)


def test_center_pixel_intersects_ground_with_metric_coordinates() -> None:
    camera = make_camera()
    measurement = measure_ground_pixel(
        camera,
        (320.0, 240.0),
        camera_to_target=pitched_camera_to_base(),
    )
    assert measurement.valid
    assert measurement.method == "ground_ray_intersection"
    assert measurement.position_m is not None
    assert measurement.position_m.x == pytest_approx(1.0, 1e-6)
    assert measurement.position_m.y == pytest_approx(0.0, 1e-6)
    assert measurement.position_m.z == pytest_approx(0.0, 1e-6)
    assert measurement.distance_m == pytest_approx(math.sqrt(2), 1e-6)


def test_direct_homography_maps_rectified_pixel_to_plane() -> None:
    camera = make_camera()
    pixels = np.asarray([[100, 100], [200, 100], [200, 200], [100, 200]], dtype=np.float64)
    plane = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    homography = estimate_ground_homography(pixels, plane)
    measurement = measure_ground_pixel(camera, (150, 150), pixel_space="pixel_rectified", homography=homography)
    assert measurement.valid and measurement.position_m is not None
    assert measurement.position_m.x == pytest_approx(0.5, 1e-6)
    assert measurement.position_m.y == pytest_approx(0.5, 1e-6)
    assert homography.rms_error_m is not None and homography.rms_error_m < 1e-9


def test_square_solvepnp_recovers_pose() -> None:
    camera = make_camera()
    objects = square_object_points(0.2)
    expected_rvec = np.asarray([0.08, -0.12, 0.03], dtype=np.float64)
    expected_tvec = np.asarray([0.05, -0.02, 1.5], dtype=np.float64)
    image, _ = cv2.projectPoints(objects, expected_rvec, expected_tvec, camera.camera_matrix, camera.dist_coeffs)
    pose = estimate_pose(camera, image.reshape(-1, 2), square_side_m=0.2)
    assert pose.valid and pose.object_to_camera is not None
    assert pose.reprojection_error_px is not None and pose.reprojection_error_px < 1e-5
    assert np.allclose(pose.object_to_camera.translation, expected_tvec, atol=1e-5)


def test_known_size_range_is_labeled_approximate() -> None:
    camera = make_camera()
    measurement = estimate_known_size_range(
        camera,
        (280.0, 200.0, 360.0, 280.0),
        physical_width_m=0.2,
    )
    assert measurement.valid
    assert measurement.method == "known_size_approx"
    assert measurement.position_camera_m is not None
    assert measurement.position_camera_m.z == pytest_approx(2.0, 1e-6)
    assert measurement.distance_m == pytest_approx(2.0, 1e-6)
    assert measurement.quality["precision"] == "low"


def pytest_approx(value: float, tolerance: float):
    """Keep this test file usable without importing pytest into production modules."""
    import pytest

    return pytest.approx(value, abs=tolerance)
