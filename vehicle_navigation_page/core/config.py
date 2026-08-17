"""车辆导航算法配置。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(slots=True)
class PerspectiveConfig:
    enabled: bool = False
    source_points_norm: tuple[tuple[float, float], ...] = (
        (0.38, 0.48), (0.62, 0.48), (0.92, 0.98), (0.08, 0.98),
    )
    destination_margin_ratio: float = 0.18
    ground_width_m: float = 0.0
    ground_depth_m: float = 0.0

    def validate(self) -> None:
        if len(self.source_points_norm) != 4:
            raise ValueError("鸟瞰源点必须恰好包含四个点")
        for point in self.source_points_norm:
            if len(point) != 2 or any(not math.isfinite(float(value)) or not 0 <= float(value) <= 1 for value in point):
                raise ValueError("鸟瞰源点必须位于归一化图像范围 [0, 1]")
        if not 0 <= self.destination_margin_ratio < 0.5:
            raise ValueError("destination_margin_ratio 必须位于 [0, 0.5)")
        if self.ground_width_m < 0 or self.ground_depth_m < 0:
            raise ValueError("地面尺寸不能为负数")

    @property
    def metric_valid(self) -> bool:
        return self.enabled and self.ground_width_m > 0 and self.ground_depth_m > 0


@dataclass(slots=True)
class LineDetectorConfig:
    roi_top_ratio: float = 0.38
    polarity: str = "dark"
    blur_size: int = 5
    morph_kernel: int = 5
    sample_count: int = 20
    min_samples: int = 7
    min_component_area_ratio: float = 0.001
    confidence_threshold: float = 0.36
    max_fit_error_norm: float = 0.12
    lookahead_norm: float = 0.18
    robust_iterations: int = 5
    huber_delta_norm: float = 0.035
    min_inlier_ratio: float = 0.65
    temporal_smoothing_alpha: float = 0.45
    max_offset_jump_norm: float = 0.24
    max_heading_jump_rad: float = 0.35
    jump_confirm_frames: int = 2

    def validate(self) -> None:
        if not 0 <= self.roi_top_ratio < 0.9:
            raise ValueError("roi_top_ratio 必须位于 [0, 0.9)")
        if self.polarity not in {"dark", "bright", "auto"}:
            raise ValueError("polarity 必须是 dark、bright 或 auto")
        if self.blur_size < 1 or self.morph_kernel < 1:
            raise ValueError("滤波核尺寸必须大于 0")
        if self.sample_count < 5 or self.min_samples < 3 or self.min_samples > self.sample_count:
            raise ValueError("采样数量无效")
        if not 0 < self.min_component_area_ratio < 1:
            raise ValueError("min_component_area_ratio 无效")
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold 无效")
        if not 0 <= self.lookahead_norm <= 1:
            raise ValueError("lookahead_norm 无效")
        if self.robust_iterations < 1 or self.huber_delta_norm <= 0:
            raise ValueError("鲁棒拟合参数无效")
        if not 0 < self.min_inlier_ratio <= 1 or not 0 < self.temporal_smoothing_alpha <= 1:
            raise ValueError("内点率或时序平滑参数无效")
        if self.max_offset_jump_norm <= 0 or self.max_heading_jump_rad <= 0 or self.jump_confirm_frames < 1:
            raise ValueError("引导线突变门限无效")


@dataclass(slots=True)
class EventDetectorConfig:
    confirm_frames: int = 3
    release_frames: int = 2
    branch_width_ratio: float = 0.48
    stop_line_width_ratio: float = 0.58
    stop_line_min_thickness_ratio: float = 0.012

    def validate(self) -> None:
        if self.confirm_frames < 1 or self.release_frames < 1:
            raise ValueError("事件确认帧数必须大于 0")
        for name in ("branch_width_ratio", "stop_line_width_ratio"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} 必须位于 (0, 1]")


@dataclass(slots=True)
class RecoveryConfig:
    lost_after_frames: int = 5
    recovery_confirm_frames: int = 4
    search_timeout_seconds: float = 3.0

    def validate(self) -> None:
        if self.lost_after_frames < 1 or self.recovery_confirm_frames < 1:
            raise ValueError("丢线和恢复确认帧数必须大于 0")
        if not math.isfinite(self.search_timeout_seconds) or self.search_timeout_seconds <= 0:
            raise ValueError("search_timeout_seconds 必须大于 0")


@dataclass(slots=True)
class TargetConfig:
    enabled: bool = True
    detection_interval: int = 4
    marker_size_m: float = 0.05
    qr_size_m: float = 0.0
    horizontal_fov_deg: float = 62.0
    stale_after_frames: int = 30

    def validate(self) -> None:
        if self.detection_interval < 1 or self.stale_after_frames < 1:
            raise ValueError("目标检测周期和过期帧数必须大于 0")
        if self.marker_size_m <= 0 or self.qr_size_m < 0:
            raise ValueError("目标物理尺寸无效")
        if not 1 <= self.horizontal_fov_deg < 180:
            raise ValueError("horizontal_fov_deg 无效")


@dataclass(slots=True)
class NavigationConfig:
    perspective: PerspectiveConfig = field(default_factory=PerspectiveConfig)
    line: LineDetectorConfig = field(default_factory=LineDetectorConfig)
    events: EventDetectorConfig = field(default_factory=EventDetectorConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    target: TargetConfig = field(default_factory=TargetConfig)

    def validate(self) -> None:
        self.perspective.validate()
        self.line.validate()
        self.events.validate()
        self.recovery.validate()
        self.target.validate()
