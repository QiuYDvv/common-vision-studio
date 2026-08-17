"""世界坐标测量的稳定数据契约。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


def finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


@dataclass(frozen=True, slots=True)
class Point3D:
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        for name in ("x", "y", "z"):
            object.__setattr__(self, name, finite(getattr(self, name), name))

    def to_dict(self) -> dict[str, float]:
        return {"x": round(self.x, 6), "y": round(self.y, 6), "z": round(self.z, 6)}


@dataclass(frozen=True, slots=True)
class SpatialMeasurement:
    """一次空间测量；无效量保持为空而不是使用零值占位。"""

    valid: bool
    method: str
    source_pixel: tuple[float, float]
    pixel_space: str
    target_frame: str
    rectified_pixel: tuple[float, float] | None = None
    position_m: Point3D | None = None
    position_camera_m: Point3D | None = None
    distance_m: float | None = None
    horizontal_distance_m: float | None = None
    bearing_deg: float | None = None
    elevation_deg: float | None = None
    calibration_id: str | None = None
    quality: dict[str, Any] = field(default_factory=dict)
    failure_reason: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.method.strip():
            raise ValueError("测量方法不能为空")
        if self.pixel_space not in {"pixel_raw", "pixel_rectified"}:
            raise ValueError("pixel_space 必须是 pixel_raw 或 pixel_rectified")
        if len(self.source_pixel) != 2:
            raise ValueError("source_pixel 必须包含两个坐标")
        for index, value in enumerate(self.source_pixel):
            finite(value, f"source_pixel[{index}]")
        if self.rectified_pixel is not None:
            for index, value in enumerate(self.rectified_pixel):
                finite(value, f"rectified_pixel[{index}]")
        for name in ("distance_m", "horizontal_distance_m", "bearing_deg", "elevation_deg"):
            value = getattr(self, name)
            if value is not None:
                finite(value, name)
        if self.distance_m is not None and self.distance_m < 0:
            raise ValueError("distance_m 不能为负数")
        if self.valid and self.failure_reason:
            raise ValueError("有效测量不能同时包含失败原因")

    @classmethod
    def invalid(
        cls,
        pixel: tuple[float, float],
        *,
        reason: str,
        method: str = "unavailable",
        pixel_space: str = "pixel_raw",
        target_frame: str = "base",
        calibration_id: str | None = None,
        quality: dict[str, Any] | None = None,
    ) -> SpatialMeasurement:
        return cls(
            valid=False,
            method=method,
            source_pixel=(float(pixel[0]), float(pixel[1])),
            pixel_space=pixel_space,
            target_frame=target_frame,
            calibration_id=calibration_id,
            quality=quality or {},
            failure_reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        rectified = None
        if self.rectified_pixel is not None:
            rectified = {"x": round(self.rectified_pixel[0], 3), "y": round(self.rectified_pixel[1], 3)}
        return {
            "valid": self.valid,
            "method": self.method,
            "source_pixel": {
                "x": round(self.source_pixel[0], 3),
                "y": round(self.source_pixel[1], 3),
                "space": self.pixel_space,
            },
            "rectified_pixel": rectified,
            "target_frame": self.target_frame,
            "position_m": None if self.position_m is None else self.position_m.to_dict(),
            "position_camera_m": None if self.position_camera_m is None else self.position_camera_m.to_dict(),
            "distance_m": None if self.distance_m is None else round(self.distance_m, 6),
            "horizontal_distance_m": None if self.horizontal_distance_m is None else round(self.horizontal_distance_m, 6),
            "bearing_deg": None if self.bearing_deg is None else round(self.bearing_deg, 4),
            "elevation_deg": None if self.elevation_deg is None else round(self.elevation_deg, 4),
            "calibration_id": self.calibration_id,
            "quality": self.quality,
            "failure_reason": self.failure_reason,
            "attributes": self.attributes,
        }
