from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class TargetDetectorConfig:
    black_threshold: int = 90
    use_otsu: bool = True
    gaussian_kernel_size: int = 5
    morphology_kernel_size: int = 5
    close_iterations: int = 2
    min_area_ratio: float = 0.02
    max_area_ratio: float = 0.95
    polygon_epsilon_ratio: float = 0.02
    expected_aspect_ratio: float = 210.0 / 297.0
    aspect_ratio_tolerance: float = 0.55
    min_rectangularity: float = 0.45
    hierarchy_bonus: float = 0.12
    min_corner_angle_deg: float = 28.0
    max_opposite_edge_ratio: float = 4.5
    min_edge_contrast: float = 18.0
    min_confidence: float = 0.58

    def validate(self) -> None:
        if not 0 <= self.black_threshold <= 255:
            raise ValueError("black_threshold 必须在 0 到 255 之间")
        for name in ("gaussian_kernel_size", "morphology_kernel_size", "close_iterations"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} 必须大于 0")
        if not 0 < self.min_area_ratio <= self.max_area_ratio <= 1:
            raise ValueError("轮廓面积比例范围无效")
        if self.polygon_epsilon_ratio <= 0 or self.aspect_ratio_tolerance <= 0:
            raise ValueError("多边形和宽高比容差必须大于 0")
        if self.expected_aspect_ratio <= 0 or not 0 <= self.min_rectangularity <= 1:
            raise ValueError("靶框几何参数无效")
        if not 5 <= self.min_corner_angle_deg < 90 or self.max_opposite_edge_ratio < 1:
            raise ValueError("靶框角度或对边比参数无效")
        if self.min_edge_contrast < 0 or not 0 <= self.min_confidence <= 1:
            raise ValueError("靶框对比度或置信度参数无效")


@dataclass(slots=True)
class HomographyConfig:
    board_width_mm: float = 210.0
    board_height_mm: float = 297.0
    max_condition_number: float = 1e8
    min_corner_angle_deg: float = 24.0
    max_opposite_edge_ratio: float = 5.0

    @property
    def center_mm(self) -> tuple[float, float]:
        return self.board_width_mm / 2.0, self.board_height_mm / 2.0

    def validate(self) -> None:
        if self.board_width_mm <= 0 or self.board_height_mm <= 0:
            raise ValueError("靶纸尺寸必须大于 0")
        if self.max_condition_number <= 1:
            raise ValueError("max_condition_number 无效")
        if not 5 <= self.min_corner_angle_deg < 90 or self.max_opposite_edge_ratio < 1:
            raise ValueError("单应几何门限无效")


@dataclass(slots=True)
class RingPlannerConfig:
    ring_radii_mm: tuple[float, ...] = (20.0, 40.0, 60.0, 80.0, 100.0)
    seconds_per_ring: float = 8.0
    dwell_seconds: float = 0.5
    start_angle_deg: float = 0.0
    clockwise: bool = True
    loop: bool = False

    def validate(self, board: HomographyConfig) -> None:
        if not self.ring_radii_mm or any(radius <= 0 for radius in self.ring_radii_mm):
            raise ValueError("ring_radii_mm 必须包含正数")
        if self.seconds_per_ring <= 0 or self.dwell_seconds < 0:
            raise ValueError("圆环时间参数无效")
        max_radius = min(board.board_width_mm, board.board_height_mm) / 2.0
        if any(radius > max_radius for radius in self.ring_radii_mm):
            raise ValueError("圆环半径超出靶纸可容纳范围")


@dataclass(slots=True)
class LaserDetectorConfig:
    enabled: bool = False
    min_value: int = 235
    min_saturation: int = 40
    hue_ranges: tuple[tuple[int, int], ...] = ((105, 179),)
    min_area_px: float = 1.0
    max_area_px: float = 250.0
    max_reference_distance_px: float = 140.0
    morphology_kernel_size: int = 3
    min_confidence: float = 0.45

    def validate(self) -> None:
        if not 0 <= self.min_value <= 255 or not 0 <= self.min_saturation <= 255:
            raise ValueError("激光 HSV 阈值无效")
        if not self.hue_ranges:
            raise ValueError("hue_ranges 不能为空")
        for lower, upper in self.hue_ranges:
            if not 0 <= lower <= 179 or not 0 <= upper <= 179:
                raise ValueError("Hue 必须在 0 到 179 之间")
        if self.min_area_px <= 0 or self.max_area_px < self.min_area_px:
            raise ValueError("激光面积范围无效")
        if self.max_reference_distance_px <= 0 or self.morphology_kernel_size < 1:
            raise ValueError("激光几何参数无效")
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("激光最低置信度无效")


@dataclass(slots=True)
class TrackerConfig:
    corner_smoothing_alpha: float = 0.35
    point_smoothing_alpha: float = 0.45
    max_lost_frames: int = 5
    max_lost_seconds: float = 0.25
    confidence_decay: float = 0.82
    max_corner_jump_ratio: float = 0.16
    max_area_change_ratio: float = 0.45
    min_confirmed_frames: int = 2

    def validate(self) -> None:
        if not 0 <= self.corner_smoothing_alpha <= 1 or not 0 <= self.point_smoothing_alpha <= 1:
            raise ValueError("跟踪平滑系数必须在 0 到 1 之间")
        if self.max_lost_frames < 0 or self.max_lost_seconds < 0:
            raise ValueError("跟踪丢失阈值不能小于 0")
        if not 0 < self.confidence_decay <= 1:
            raise ValueError("confidence_decay 必须在 (0, 1] 内")
        if self.max_corner_jump_ratio <= 0 or not 0 < self.max_area_change_ratio < 1:
            raise ValueError("跟踪突跳门限无效")
        if self.min_confirmed_frames < 1:
            raise ValueError("跟踪确认帧数必须大于 0")


@dataclass(slots=True)
class ControllerConfig:
    pan_kp: float = 0.012
    pan_kd: float = 0.003
    tilt_kp: float = 0.012
    tilt_kd: float = 0.003
    derivative_filter_alpha: float = 0.35
    pan_deadband_px: float = 2.0
    tilt_deadband_px: float = 2.0
    pan_max_output: float = 1.0
    tilt_max_output: float = 1.0
    pan_sign: float = 1.0
    tilt_sign: float = 1.0
    stable_error_px: float = 3.0
    stable_frames_required: int = 5
    min_dt_seconds: float = 1e-3
    max_dt_seconds: float = 0.2
    max_output_step: float = 0.22
    max_slew_per_second: float = 8.0
    unlock_error_px: float = 6.0

    def validate(self) -> None:
        if not 0 <= self.derivative_filter_alpha <= 1:
            raise ValueError("derivative_filter_alpha 必须在 0 到 1 之间")
        if self.pan_deadband_px < 0 or self.tilt_deadband_px < 0 or self.stable_error_px < 0:
            raise ValueError("控制死区和稳定阈值不能小于 0")
        if self.pan_max_output <= 0 or self.tilt_max_output <= 0:
            raise ValueError("控制输出上限必须大于 0")
        if self.stable_frames_required < 1 or self.min_dt_seconds <= 0 or self.max_dt_seconds < self.min_dt_seconds:
            raise ValueError("控制时间参数无效")
        if self.max_output_step <= 0 or self.max_slew_per_second <= 0:
            raise ValueError("控制输出斜率参数无效")
        if self.unlock_error_px < self.stable_error_px:
            raise ValueError("解锁误差必须不小于稳定误差")


@dataclass(slots=True)
class VisualizationConfig:
    enabled: bool = True
    show_text: bool = True
    line_thickness: int = 2
    point_radius: int = 6


@dataclass(slots=True)
class AimingVisionConfig:
    target_detector: TargetDetectorConfig = field(default_factory=TargetDetectorConfig)
    homography: HomographyConfig = field(default_factory=HomographyConfig)
    ring_planner: RingPlannerConfig = field(default_factory=RingPlannerConfig)
    laser_detector: LaserDetectorConfig = field(default_factory=LaserDetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    default_mode: str = "center"
    laser_calibration_path: Path | None = None
    allow_reference_fallback: bool = False
    require_fresh_target: bool = True

    def validate(self) -> None:
        self.target_detector.validate()
        self.homography.validate()
        self.ring_planner.validate(self.homography)
        self.laser_detector.validate()
        self.tracker.validate()
        self.controller.validate()
        if self.default_mode not in {"center", "ring_time"}:
            raise ValueError("default_mode 必须是 center 或 ring_time")
