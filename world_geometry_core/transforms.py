"""显式坐标系名称的刚体变换。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


def _rotation_matrix_to_quaternion(matrix: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(m))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw, qx = 0.25 * scale, (m[2, 1] - m[1, 2]) / scale
        qy, qz = (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(m)))
        if index == 0:
            scale = math.sqrt(max(1e-15, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
            qw, qx = (m[2, 1] - m[1, 2]) / scale, 0.25 * scale
            qy, qz = (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale
        elif index == 1:
            scale = math.sqrt(max(1e-15, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
            qw, qy = (m[0, 2] - m[2, 0]) / scale, 0.25 * scale
            qx, qz = (m[0, 1] + m[1, 0]) / scale, (m[1, 2] + m[2, 1]) / scale
        else:
            scale = math.sqrt(max(1e-15, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
            qw, qz = (m[1, 0] - m[0, 1]) / scale, 0.25 * scale
            qx, qy = (m[0, 2] + m[2, 0]) / scale, (m[1, 2] + m[2, 1]) / scale
    values = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    values /= max(float(np.linalg.norm(values)), 1e-12)
    return tuple(float(value) for value in values)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class RigidTransform:
    """从 source_frame 到 target_frame 的 T_target_source。"""

    source_frame: str
    target_frame: str
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)
        translation = np.asarray(self.translation, dtype=np.float64).reshape(3)
        if not self.source_frame.strip() or not self.target_frame.strip():
            raise ValueError("坐标系名称不能为空")
        if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
            raise ValueError("刚体变换包含非有限值")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) < 0.999:
            raise ValueError("rotation 不是有效旋转矩阵")
        object.__setattr__(self, "rotation", rotation.copy())
        object.__setattr__(self, "translation", translation.copy())

    @classmethod
    def identity(cls, frame: str) -> RigidTransform:
        return cls(frame, frame, np.eye(3), np.zeros(3))

    @classmethod
    def from_rvec_tvec(
        cls,
        rvec: np.ndarray,
        tvec: np.ndarray,
        *,
        source_frame: str,
        target_frame: str,
    ) -> RigidTransform:
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        return cls(source_frame, target_frame, rotation, np.asarray(tvec, dtype=np.float64).reshape(3))

    @classmethod
    def from_matrix(cls, matrix: np.ndarray, *, source_frame: str, target_frame: str) -> RigidTransform:
        values = np.asarray(matrix, dtype=np.float64)
        if values.shape != (4, 4) or not np.allclose(values[3], [0, 0, 0, 1], atol=1e-8):
            raise ValueError("齐次变换必须是有效的 4x4 矩阵")
        return cls(source_frame, target_frame, values[:3, :3], values[:3, 3])

    @property
    def matrix(self) -> np.ndarray:
        result = np.eye(4, dtype=np.float64)
        result[:3, :3] = self.rotation
        result[:3, 3] = self.translation
        return result

    @property
    def quaternion_xyzw(self) -> tuple[float, float, float, float]:
        return _rotation_matrix_to_quaternion(self.rotation)

    @property
    def euler_zyx_deg(self) -> tuple[float, float, float]:
        """返回 yaw、pitch、roll，采用 Z-Y-X 外旋约定。"""
        r = self.rotation
        pitch = math.asin(float(np.clip(-r[2, 0], -1.0, 1.0)))
        if abs(math.cos(pitch)) > 1e-8:
            roll = math.atan2(r[2, 1], r[2, 2])
            yaw = math.atan2(r[1, 0], r[0, 0])
        else:
            roll = 0.0
            yaw = math.atan2(-r[0, 1], r[1, 1])
        return tuple(math.degrees(value) for value in (yaw, pitch, roll))

    def apply(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=np.float64)
        original_shape = values.shape
        values = values.reshape(-1, 3)
        transformed = (self.rotation @ values.T).T + self.translation
        return transformed.reshape(original_shape)

    def inverse(self) -> RigidTransform:
        rotation = self.rotation.T
        return RigidTransform(self.target_frame, self.source_frame, rotation, -(rotation @ self.translation))

    def compose(self, other: RigidTransform) -> RigidTransform:
        """返回 self × other；other 的目标坐标系必须是 self 的源坐标系。"""
        if other.target_frame != self.source_frame:
            raise ValueError(f"无法连接 {other.target_frame} 到 {self.source_frame}")
        return RigidTransform(
            other.source_frame,
            self.target_frame,
            self.rotation @ other.rotation,
            self.rotation @ other.translation + self.translation,
        )

    def to_dict(self) -> dict[str, Any]:
        yaw, pitch, roll = self.euler_zyx_deg
        qx, qy, qz, qw = self.quaternion_xyzw
        return {
            "source_frame": self.source_frame,
            "target_frame": self.target_frame,
            "matrix": self.matrix.round(10).tolist(),
            "translation_m": {
                "x": round(float(self.translation[0]), 6),
                "y": round(float(self.translation[1]), 6),
                "z": round(float(self.translation[2]), 6),
            },
            "rotation_quaternion": {"x": qx, "y": qy, "z": qz, "w": qw},
            "euler_zyx_deg": {"yaw": round(yaw, 5), "pitch": round(pitch, 5), "roll": round(roll, 5)},
        }
