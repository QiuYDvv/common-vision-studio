"""车辆导航流水线的稳定输出契约。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


def _optional_round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


class NavigationCommand(str, Enum):
    HOLD = "hold"
    LEFT = "left"
    RIGHT = "right"
    STRAIGHT = "straight"
    STOP = "stop"
    SEARCH = "search"


class NavigationState(str, Enum):
    IDLE = "idle"
    TRACKING = "tracking"
    APPROACH_INTERSECTION = "approach_intersection"
    STOPPING = "stopping"
    EXECUTING_TURN = "executing_turn"
    LOST_SEARCH = "lost_search"
    RECOVERY = "recovery"
    FAULT = "fault"


@dataclass(frozen=True, slots=True)
class LineEstimate:
    detected: bool = False
    confidence: float = 0.0
    center_offset_norm: float | None = None
    center_offset_m: float | None = None
    heading_error_rad: float | None = None
    curvature_norm: float | None = None
    curvature_per_m: float | None = None
    lookahead_norm: float = 0.18
    fit_error_norm: float | None = None
    sample_count: int = 0
    path_points: tuple[tuple[float, float], ...] = ()
    inlier_ratio: float = 0.0
    temporally_stable: bool = False

    @property
    def heading_error_deg(self) -> float | None:
        if self.heading_error_rad is None:
            return None
        return math.degrees(self.heading_error_rad)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "confidence": round(float(self.confidence), 4),
            "center_offset_norm": _optional_round(self.center_offset_norm),
            "center_offset_m": _optional_round(self.center_offset_m, 5),
            "heading_error_rad": _optional_round(self.heading_error_rad, 6),
            "heading_error_deg": _optional_round(self.heading_error_deg, 3),
            "curvature_norm": _optional_round(self.curvature_norm, 6),
            "curvature_per_m": _optional_round(self.curvature_per_m, 6),
            "lookahead_norm": round(float(self.lookahead_norm), 4),
            "fit_error_norm": _optional_round(self.fit_error_norm, 6),
            "sample_count": int(self.sample_count),
            "path_points": [[round(x, 2), round(y, 2)] for x, y in self.path_points],
            "inlier_ratio": round(float(self.inlier_ratio), 4),
            "temporally_stable": self.temporally_stable,
        }


@dataclass(frozen=True, slots=True)
class RoadEvents:
    intersection: str = "none"
    intersection_confidence: float = 0.0
    available_directions: tuple[str, ...] = ()
    stop_line: bool = False
    stop_line_confidence: float = 0.0
    stop_line_distance_norm: float | None = None
    stop_line_distance_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "intersection": self.intersection,
            "intersection_confidence": round(float(self.intersection_confidence), 4),
            "available_directions": list(self.available_directions),
            "stop_line": self.stop_line,
            "stop_line_confidence": round(float(self.stop_line_confidence), 4),
            "stop_line_distance_norm": _optional_round(self.stop_line_distance_norm),
            "stop_line_distance_m": _optional_round(self.stop_line_distance_m, 4),
        }


@dataclass(frozen=True, slots=True)
class TargetEstimate:
    detected: bool = False
    target_id: str | None = None
    category: str | None = None
    confidence: float = 0.0
    bearing_rad: float | None = None
    distance_m: float | None = None
    bbox: tuple[float, float, float, float] | None = None
    age_frames: int = 0

    @property
    def bearing_deg(self) -> float | None:
        return None if self.bearing_rad is None else math.degrees(self.bearing_rad)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "target_id": self.target_id,
            "category": self.category,
            "confidence": round(float(self.confidence), 4),
            "bearing_rad": _optional_round(self.bearing_rad, 6),
            "bearing_deg": _optional_round(self.bearing_deg, 3),
            "distance_m": _optional_round(self.distance_m, 5),
            "bbox": None if self.bbox is None else [round(float(value), 2) for value in self.bbox],
            "age_frames": int(self.age_frames),
        }


@dataclass(frozen=True, slots=True)
class NavigationDecision:
    state: NavigationState = NavigationState.IDLE
    command: NavigationCommand = NavigationCommand.HOLD
    reason: str = "idle"
    route_request: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "command": self.command.value,
            "reason": self.reason,
            "route_request": self.route_request,
        }


@dataclass(frozen=True, slots=True)
class RecoveryStatus:
    lost_frames: int = 0
    recovery_frames: int = 0
    search_direction: str | None = None
    search_elapsed_seconds: float = 0.0
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "lost_frames": int(self.lost_frames),
            "recovery_frames": int(self.recovery_frames),
            "search_direction": self.search_direction,
            "search_elapsed_seconds": round(float(self.search_elapsed_seconds), 3),
            "timed_out": self.timed_out,
        }


@dataclass(frozen=True, slots=True)
class NavigationResult:
    frame_id: int
    timestamp: float
    processing_ms: float
    line: LineEstimate
    events: RoadEvents
    navigation: NavigationDecision
    recovery: RecoveryStatus
    target: TargetEstimate
    calibration_valid: bool
    perspective_valid: bool
    control_allowed: bool
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "frame_id": int(self.frame_id),
            "timestamp": round(float(self.timestamp), 6),
            "processing_ms": round(float(self.processing_ms), 3),
            "line": self.line.to_dict(),
            "events": self.events.to_dict(),
            "navigation": self.navigation.to_dict(),
            "recovery": self.recovery.to_dict(),
            "target": self.target.to_dict(),
            "calibration_valid": self.calibration_valid,
            "perspective_valid": self.perspective_valid,
            "control_allowed": self.control_allowed,
            "debug": self.debug,
        }
