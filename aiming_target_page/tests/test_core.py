from __future__ import annotations

import cv2
import numpy as np

from aiming_target_page.core.aiming_controller import AimingController
from aiming_target_page.core.config import ControllerConfig, LaserDetectorConfig, RingPlannerConfig
from aiming_target_page.core.homography import board_to_image_points, build_board_homography, image_to_board_points
from aiming_target_page.core.laser_detector import LaserDetector
from aiming_target_page.core.models import AimingMode
from aiming_target_page.core.pipeline import AimingVisionPipeline
from aiming_target_page.core.ring_planner import TimeBasedRingPlanner
from aiming_target_page.core.target_detector import TargetDetector
from aiming_target_page.core.target_tracker import TargetTracker


def make_target_frame() -> np.ndarray:
    frame = np.full((480, 640, 3), 245, dtype=np.uint8)
    cv2.rectangle(frame, (210, 70), (430, 382), (25, 25, 25), -1)
    cv2.rectangle(frame, (224, 84), (416, 368), (245, 245, 245), -1)
    return frame


def test_target_detector_finds_a4_border() -> None:
    detection = TargetDetector().detect(make_target_frame())
    assert detection.detected
    assert detection.corners is not None
    assert detection.confidence > 0.4


def test_target_detector_rejects_solid_dark_quadrilateral_without_a4_interior() -> None:
    frame = np.full((480, 640, 3), 245, np.uint8)
    cv2.rectangle(frame, (210, 70), (430, 382), (20, 20, 20), -1)
    detection = TargetDetector().detect(frame)
    assert not detection.detected
    assert detection.reason == "quality_gate_failed"


def test_homography_round_trip() -> None:
    image_corners = np.array([[200, 70], [440, 85], [420, 390], [210, 370]], dtype=np.float32)
    result = build_board_homography(image_corners, 210, 297)
    assert result.valid
    points = np.array([[0, 0], [105, 148.5], [210, 297]], dtype=np.float32)
    pixels = board_to_image_points(points, result.board_to_image)
    recovered = image_to_board_points(pixels, result.image_to_board)
    np.testing.assert_allclose(recovered, points, atol=1e-3)


def test_ring_planner_boundaries_and_finish() -> None:
    planner = TimeBasedRingPlanner(RingPlannerConfig(ring_radii_mm=(60.0,), seconds_per_ring=2.0, dwell_seconds=0.5))
    first = planner.sample(10.0)
    dwell = planner.sample(10.49)
    moving = planner.sample(11.5)
    finished = planner.sample(12.6)
    assert first.phase == 0.0
    assert dwell.phase == 0.0
    assert 0.0 < moving.phase < 1.0
    assert finished.finished and not finished.active


def test_laser_hue_range_is_required() -> None:
    config = LaserDetectorConfig(enabled=True, hue_ranges=((100, 130),), min_area_px=5, max_area_px=1000)
    detector = LaserDetector(config)
    board = np.array([[0, 0], [639, 0], [639, 479], [0, 479]], dtype=np.float32)
    allowed = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.circle(allowed, (320, 240), 8, (255, 0, 0), -1)
    rejected = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.circle(rejected, (320, 240), 8, (0, 255, 255), -1)
    assert detector.detect(allowed, board, (320, 240)).detected
    assert not detector.detect(rejected, board, (320, 240)).detected


def test_controller_deadband_zeroes_derivative_output() -> None:
    controller = AimingController(ControllerConfig(pan_kp=0.01, pan_kd=0.2, pan_deadband_px=2.0))
    controller.update(10.0, 0.0, target_valid=True, now=1.0)
    command = controller.update(1.0, 0.0, target_valid=True, now=1.03)
    assert command.pan == 0.0


def test_controller_limits_output_slew() -> None:
    controller = AimingController(ControllerConfig(
        pan_kp=1.0, pan_kd=0.0, max_output_step=0.10, max_slew_per_second=1.0,
    ))
    first = controller.update(100.0, 0.0, target_valid=True, now=1.0)
    second = controller.update(100.0, 0.0, target_valid=True, now=1.01)
    assert first.pan == 0.10
    assert second.pan <= 0.111


def test_tracker_rejects_implausible_corner_jump() -> None:
    tracker = TargetTracker()
    corners = np.asarray([[100, 80], [300, 80], [300, 360], [100, 360]], np.float32)
    tracker.update(corners, 0.9, now=1.0)
    _, confirmed, _, _ = tracker.update(corners + 1, 0.9, now=1.02)
    assert confirmed
    _, still_cached, _, lost = tracker.update(corners + 150, 0.9, now=1.04)
    assert still_cached and lost == 1
    assert not tracker.last_measurement_accepted
    assert tracker.rejection_reason == "corner_jump"


def test_pipeline_requires_calibrated_reference_for_control() -> None:
    pipeline = AimingVisionPipeline()
    pipeline.process(make_target_frame(), now=1.0)
    result = pipeline.process(make_target_frame(), now=1.02)
    assert result.raw_target_detected
    assert result.homography_valid
    assert not result.control_allowed
    assert not result.detected


def test_pipeline_center_mode_accepts_explicit_reference() -> None:
    from aiming_target_page.core.laser_calibration import LaserReferenceModel

    pipeline = AimingVisionPipeline(laser_reference=LaserReferenceModel(default_pixel=(320.0, 240.0)))
    pipeline.process(make_target_frame(), now=1.0, mode=AimingMode.CENTER)
    result = pipeline.process(make_target_frame(), now=1.02, mode=AimingMode.CENTER)
    assert result.control_allowed
    assert result.target_board_mm == (105.0, 148.5)
