from __future__ import annotations

import time

import numpy as np

from .aiming_controller import AimingController
from .config import AimingVisionConfig
from .homography import board_to_image_points, build_board_homography, estimate_board_height_px
from .laser_calibration import LaserReferenceModel
from .laser_detector import LaserDetector
from .models import AimingMode, AimingVisionResult, LaserDetection
from .ring_planner import TimeBasedRingPlanner
from .target_detector import TargetDetector
from .target_tracker import PointTracker, TargetTracker
from .visualization import draw_aiming_overlay


class AimingVisionPipeline:
    """Stateful single-frame pipeline for A4 target aiming."""

    def __init__(
        self,
        config: AimingVisionConfig | None = None,
        laser_reference: LaserReferenceModel | None = None,
    ) -> None:
        self.config = config or AimingVisionConfig()
        self.config.validate()
        self.target_detector = TargetDetector(self.config.target_detector)
        self.target_tracker = TargetTracker(self.config.tracker)
        self.laser_point_tracker = PointTracker(self.config.tracker.point_smoothing_alpha)
        self.ring_planner = TimeBasedRingPlanner(self.config.ring_planner, self.config.homography)
        self.laser_detector = LaserDetector(self.config.laser_detector)
        self.controller = AimingController(self.config.controller)
        if laser_reference is not None:
            self.laser_reference = laser_reference
        elif self.config.laser_calibration_path is not None:
            self.laser_reference = LaserReferenceModel.load(self.config.laser_calibration_path)
        else:
            self.laser_reference = LaserReferenceModel()
        self.mode = AimingMode(self.config.default_mode)

    def set_mode(self, mode: AimingMode | str, *, restart_ring_timer: bool = True, now: float | None = None) -> None:
        new_mode = AimingMode(mode)
        if new_mode == AimingMode.RING_TIME and restart_ring_timer:
            self.ring_planner.restart(now)
        if new_mode != self.mode:
            self.controller.reset()
        self.mode = new_mode

    def reset(self) -> None:
        self.target_tracker.reset()
        self.laser_point_tracker.reset()
        self.ring_planner.reset()
        self.controller.reset()

    def process(
        self,
        frame: np.ndarray,
        *,
        now: float | None = None,
        mode: AimingMode | str | None = None,
        calibration_valid: bool = True,
    ) -> AimingVisionResult:
        if frame is None or frame.size == 0:
            raise ValueError("输入图像为空")
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("输入必须是 BGR uint8 图像")
        current_time = time.monotonic() if now is None else float(now)
        if mode is not None and AimingMode(mode) != self.mode:
            self.set_mode(mode, now=current_time)

        detection = self.target_detector.detect(frame)
        tracked_corners, tracked_valid, confidence, lost_frames = self.target_tracker.update(
            detection.corners if detection.detected else None,
            detection.confidence,
            current_time,
        )

        target_board_mm: tuple[float, float] | None = None
        target_pixel: tuple[float, float] | None = None
        laser_pixel: tuple[float, float] | None = None
        laser_detected = False
        ring_plan = None
        homography_valid = False
        mapping_valid = False
        board_height_px: float | None = None
        laser_detection = LaserDetection(False, None, 0.0)
        expected_laser: tuple[float, float] | None = None
        homography_geometry_score = 0.0

        if tracked_valid and tracked_corners is not None:
            homography = build_board_homography(
                tracked_corners,
                self.config.homography.board_width_mm,
                self.config.homography.board_height_mm,
                self.config.homography.max_condition_number,
                self.config.homography.min_corner_angle_deg,
                self.config.homography.max_opposite_edge_ratio,
            )
            homography_valid = homography.valid
            homography_geometry_score = homography.geometry_score
            if homography.valid and homography.board_to_image is not None and homography.ordered_corners is not None:
                tracked_corners = homography.ordered_corners
                board_height_px = estimate_board_height_px(tracked_corners)
                if self.mode == AimingMode.CENTER:
                    target_board_mm = self.config.homography.center_mm
                else:
                    ring_plan = self.ring_planner.sample(current_time)
                    target_board_mm = ring_plan.board_point_mm
                mapped = board_to_image_points(np.asarray([target_board_mm], dtype=np.float32), homography.board_to_image)[0]
                mapping_valid = bool(np.all(np.isfinite(mapped)) and 0 <= mapped[0] < frame.shape[1] and 0 <= mapped[1] < frame.shape[0])
                if mapping_valid:
                    target_pixel = float(mapped[0]), float(mapped[1])
                expected_laser = self.laser_reference.get_reference((frame.shape[1], frame.shape[0]), board_height_px)
                laser_detection = self.laser_detector.detect(frame, tracked_corners, expected_laser)
                if laser_detection.detected and laser_detection.pixel is not None:
                    laser_pixel = self.laser_point_tracker.update(laser_detection.pixel)
                    laser_detected = True
                else:
                    self.laser_point_tracker.reset()
                    if self.config.allow_reference_fallback or self.laser_reference.calibrated:
                        laser_pixel = expected_laser

        laser_reference_calibrated = self.laser_reference.calibrated
        if self.config.laser_detector.enabled:
            laser_source_allowed = (
                laser_detected and laser_detection.confidence >= self.config.laser_detector.min_confidence
            ) or self.config.allow_reference_fallback
        else:
            laser_source_allowed = laser_reference_calibrated or self.config.allow_reference_fallback
        fresh_target_allowed = self.target_tracker.last_measurement_accepted or not self.config.require_fresh_target
        board_quality_allowed = confidence >= self.config.target_detector.min_confidence
        control_allowed = bool(
            fresh_target_allowed
            and tracked_valid
            and board_quality_allowed
            and homography_valid
            and mapping_valid
            and calibration_valid
            and laser_source_allowed
            and target_pixel is not None
            and laser_pixel is not None
        )
        blockers = [
            name for name, allowed in (
                ("fresh_target", fresh_target_allowed),
                ("confirmed_target", tracked_valid),
                ("board_quality", board_quality_allowed),
                ("homography", homography_valid),
                ("mapping", mapping_valid),
                ("camera_calibration", calibration_valid),
                ("laser_source", laser_source_allowed),
            ) if not allowed
        ]

        if control_allowed and target_pixel is not None and laser_pixel is not None:
            error_u = target_pixel[0] - laser_pixel[0]
            error_v = target_pixel[1] - laser_pixel[1]
            control = self.controller.update(error_u, error_v, target_valid=True, now=current_time)
        else:
            error_u = error_v = 0.0
            control = self.controller.update(0.0, 0.0, target_valid=False, now=current_time)

        processed_frame = draw_aiming_overlay(
            frame,
            mode=self.mode,
            board_corners=tracked_corners,
            target_pixel=target_pixel,
            laser_pixel=laser_pixel,
            laser_detected=laser_detected,
            control=control,
            ring_plan=ring_plan,
            board_confidence=confidence,
            control_allowed=control_allowed,
            calibration_valid=calibration_valid,
            config=self.config.visualization,
        )
        return AimingVisionResult(
            detected=control_allowed,
            mode=self.mode,
            board_corners=tracked_corners,
            board_confidence=confidence,
            target_board_mm=target_board_mm,
            target_pixel=target_pixel,
            laser_pixel=laser_pixel,
            laser_detected=laser_detected,
            error_u=float(error_u),
            error_v=float(error_v),
            control=control,
            ring_plan=ring_plan,
            processed_frame=processed_frame,
            debug={
                "raw_detection": detection,
                "laser_detection": laser_detection,
                "expected_laser": expected_laser,
                "lost_frames": lost_frames,
                "mapping_valid": mapping_valid,
                "board_height_px": board_height_px,
                "homography_condition_number": None if not homography_valid else homography.condition_number,
                "homography_geometry_score": homography_geometry_score,
                "target_measurement_accepted": self.target_tracker.last_measurement_accepted,
                "target_rejection_reason": self.target_tracker.rejection_reason,
                "control_blockers": blockers,
            },
            raw_target_detected=detection.detected,
            tracked_target_valid=tracked_valid,
            homography_valid=homography_valid,
            calibration_valid=bool(calibration_valid),
            laser_reference_calibrated=laser_reference_calibrated,
            laser_observed=laser_detected,
            control_allowed=control_allowed,
        )
