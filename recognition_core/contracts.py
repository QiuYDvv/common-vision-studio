"""所有识别后端共享的数据契约。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np


def _finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


@dataclass(frozen=True, slots=True)
class Point2D:
    x: float
    y: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _finite(self.x, "x"))
        object.__setattr__(self, "y", _finite(self.y, "y"))

    def to_dict(self) -> dict[str, Any]:
        return {"x": round(self.x, 3), "y": round(self.y, 3), "unit": "pixel"}


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        for name in ("x_min", "y_min", "x_max", "y_max"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("边界框必须具有正宽度和正高度")

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def center(self) -> Point2D:
        return Point2D((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def intersection_over_union(self, other: BoundingBox) -> float:
        width = max(0.0, min(self.x_max, other.x_max) - max(self.x_min, other.x_min))
        height = max(0.0, min(self.y_max, other.y_max) - max(self.y_min, other.y_min))
        intersection = width * height
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "x_min": round(self.x_min, 3),
            "y_min": round(self.y_min, 3),
            "x_max": round(self.x_max, 3),
            "y_max": round(self.y_max, 3),
        }


@dataclass(frozen=True, slots=True)
class PoseEstimate:
    translation_m: tuple[float, float, float]
    rotation_quaternion: tuple[float, float, float, float]
    rotation_rvec: tuple[float, float, float]
    reprojection_error_px: float
    coordinate_frame: str = "camera"

    def __post_init__(self) -> None:
        if len(self.translation_m) != 3 or len(self.rotation_quaternion) != 4 or len(self.rotation_rvec) != 3:
            raise ValueError("姿态向量维度无效")
        for value in (*self.translation_m, *self.rotation_quaternion, *self.rotation_rvec):
            _finite(value, "姿态")
        if _finite(self.reprojection_error_px, "重投影误差") < 0:
            raise ValueError("重投影误差不能为负数")

    @property
    def distance_m(self) -> float:
        return float(np.linalg.norm(np.asarray(self.translation_m, dtype=np.float64)))

    def to_dict(self) -> dict[str, Any]:
        tx, ty, tz = self.translation_m
        qx, qy, qz, qw = self.rotation_quaternion
        return {
            "coordinate_frame": self.coordinate_frame,
            "translation_m": {"x": round(tx, 6), "y": round(ty, 6), "z": round(tz, 6)},
            "rotation_quaternion": {"x": round(qx, 7), "y": round(qy, 7), "z": round(qz, 7), "w": round(qw, 7)},
            "rotation_rvec": [round(value, 7) for value in self.rotation_rvec],
            "reprojection_error_px": round(self.reprojection_error_px, 4),
        }


@dataclass(slots=True)
class RecognitionContext:
    frame_id: int
    timestamp: float
    monotonic_timestamp: float
    camera_matrix: np.ndarray | None = None
    dist_coeffs: np.ndarray | None = None
    cache: dict[str, Any] = field(default_factory=dict)

    @property
    def calibrated(self) -> bool:
        return self.camera_matrix is not None and self.dist_coeffs is not None


@dataclass(frozen=True, slots=True)
class TargetObservation:
    category: str
    center: Point2D
    bbox: BoundingBox
    confidence: float
    pose: PoseEstimate | None
    distance_m: float | None
    timestamp: float
    recognizer: str
    target_id: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.category).strip():
            raise ValueError("目标类别不能为空")
        if not str(self.recognizer).strip():
            raise ValueError("识别器名称不能为空")
        confidence = _finite(self.confidence, "置信度")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("置信度必须位于 [0, 1]")
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "timestamp", _finite(self.timestamp, "时间戳"))
        if self.distance_m is not None:
            distance = _finite(self.distance_m, "距离")
            if distance < 0:
                raise ValueError("距离不能为负数")
            object.__setattr__(self, "distance_m", distance)

    def with_target_id(self, target_id: str) -> TargetObservation:
        return replace(self, target_id=target_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "category": self.category,
            "center": self.center.to_dict(),
            "bbox": self.bbox.to_dict(),
            "confidence": round(self.confidence, 4),
            "pose": None if self.pose is None else self.pose.to_dict(),
            "distance_m": None if self.distance_m is None else round(self.distance_m, 6),
            "timestamp": round(self.timestamp, 6),
            "recognizer": self.recognizer,
            "attributes": self.attributes,
        }


@dataclass(frozen=True, slots=True)
class RecognitionBatch:
    frame_id: int
    timestamp: float
    targets: tuple[TargetObservation, ...]
    processing_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "frame_id": self.frame_id,
            "timestamp": round(self.timestamp, 6),
            "processing_ms": round(self.processing_ms, 3),
            "target_count": len(self.targets),
            "targets": [target.to_dict() for target in self.targets],
        }
