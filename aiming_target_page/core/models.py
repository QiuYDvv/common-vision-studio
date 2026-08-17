from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class AimingMode(str, Enum):
    CENTER = "center"
    RING_TIME = "ring_time"


@dataclass(slots=True)
class TargetDetection:
    detected: bool
    corners: np.ndarray | None
    confidence: float
    mask: np.ndarray | None = None
    contour_area: float = 0.0
    geometry_score: float = 0.0
    min_corner_angle_deg: float = 0.0
    edge_contrast: float = 0.0
    reason: str = "not_detected"


@dataclass(slots=True)
class HomographyResult:
    valid: bool
    image_to_board: np.ndarray | None
    board_to_image: np.ndarray | None
    ordered_corners: np.ndarray | None
    condition_number: float | None = None
    area_px: float = 0.0
    geometry_score: float = 0.0
    min_corner_angle_deg: float = 0.0
    max_opposite_edge_ratio: float | None = None


@dataclass(slots=True)
class RingPlan:
    active: bool
    finished: bool
    ring_index: int
    ring_count: int
    radius_mm: float
    phase: float
    angle_rad: float
    board_point_mm: tuple[float, float]
    elapsed_seconds: float
    cycle_index: int = 0


@dataclass(slots=True)
class LaserDetection:
    detected: bool
    pixel: tuple[float, float] | None
    confidence: float
    area_px: float = 0.0
    mask: np.ndarray | None = None
    distance_px: float | None = None
    circularity: float = 0.0
    peak_value: float = 0.0


@dataclass(slots=True)
class ControlCommand:
    pan: float
    tilt: float
    error_u: float
    error_v: float
    locked: bool
    stable_frames: int
    dt_seconds: float


@dataclass(slots=True)
class AimingVisionResult:
    detected: bool
    mode: AimingMode
    board_corners: np.ndarray | None
    board_confidence: float
    target_board_mm: tuple[float, float] | None
    target_pixel: tuple[float, float] | None
    laser_pixel: tuple[float, float] | None
    laser_detected: bool
    error_u: float
    error_v: float
    control: ControlCommand
    ring_plan: RingPlan | None
    processed_frame: np.ndarray
    debug: dict[str, Any]
    raw_target_detected: bool = False
    tracked_target_valid: bool = False
    homography_valid: bool = False
    calibration_valid: bool = True
    laser_reference_calibrated: bool = False
    laser_observed: bool = False
    control_allowed: bool = False
