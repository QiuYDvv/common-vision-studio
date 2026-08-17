"""版本化世界坐标标定配置。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import CameraCalibration
from .transforms import RigidTransform


@dataclass(slots=True)
class GroundHomographyCalibration:
    pixel_to_plane: np.ndarray
    plane_to_pixel: np.ndarray
    target_frame: str = "base"
    input_space: str = "pixel_rectified"
    rms_error_m: float | None = None
    max_error_m: float | None = None
    inlier_count: int | None = None
    point_count: int | None = None
    condition_number: float | None = None

    def __post_init__(self) -> None:
        self.pixel_to_plane = np.asarray(self.pixel_to_plane, dtype=np.float64).reshape(3, 3)
        self.plane_to_pixel = np.asarray(self.plane_to_pixel, dtype=np.float64).reshape(3, 3)
        if self.input_space != "pixel_rectified":
            raise ValueError("地面单应性必须使用 pixel_rectified 输入")
        if not np.all(np.isfinite(self.pixel_to_plane)) or not np.all(np.isfinite(self.plane_to_pixel)):
            raise ValueError("单应矩阵包含非有限值")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pixel_to_plane": self.pixel_to_plane.round(12).tolist(),
            "plane_to_pixel": self.plane_to_pixel.round(12).tolist(),
            "target_frame": self.target_frame,
            "input_space": self.input_space,
            "rms_error_m": self.rms_error_m,
            "max_error_m": self.max_error_m,
            "inlier_count": self.inlier_count,
            "point_count": self.point_count,
            "condition_number": self.condition_number,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> GroundHomographyCalibration:
        return cls(
            values["pixel_to_plane"], values["plane_to_pixel"],
            target_frame=str(values.get("target_frame", "base")),
            input_space=str(values.get("input_space", "pixel_rectified")),
            rms_error_m=values.get("rms_error_m"), max_error_m=values.get("max_error_m"),
            inlier_count=values.get("inlier_count"), point_count=values.get("point_count"),
            condition_number=values.get("condition_number"),
        )


@dataclass(slots=True)
class WorldCalibrationProfile:
    camera: CameraCalibration
    camera_to_target: RigidTransform | None = None
    ground_homography: GroundHomographyCalibration | None = None
    target_frame: str = "base"
    schema_version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None

    @property
    def profile_id(self) -> str:
        payload = json.dumps(self.to_dict(include_id=False), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return f"world-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"

    def to_dict(self, *, include_id: bool = True) -> dict[str, Any]:
        camera = {
            "camera_matrix": self.camera.camera_matrix.tolist(),
            "dist_coeffs": self.camera.dist_coeffs.reshape(-1).tolist(),
            "image_size": list(self.camera.image_size),
            "lens_model": self.camera.lens_model,
            "intrinsics_source": None if self.camera.source_path is None else str(self.camera.source_path),
            "quality": self.camera.quality,
        }
        transform = None
        if self.camera_to_target is not None:
            transform = {
                "source_frame": self.camera_to_target.source_frame,
                "target_frame": self.camera_to_target.target_frame,
                "matrix": self.camera_to_target.matrix.round(12).tolist(),
            }
        result = {
            "schema_version": self.schema_version,
            "target_frame": self.target_frame,
            "camera": camera,
            "camera_to_target": transform,
            "ground_homography": None if self.ground_homography is None else self.ground_homography.to_dict(),
            "metadata": self.metadata,
        }
        if include_id:
            result["profile_id"] = self.profile_id
        return result

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=output.parent, prefix=f".{output.name}.", suffix=".tmp")
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        self.source_path = output.resolve()
        return self.source_path

    @classmethod
    def from_intrinsics(cls, path: str | Path, *, target_frame: str = "base") -> WorldCalibrationProfile:
        return cls(CameraCalibration.load_npz(path), target_frame=target_frame)

    @classmethod
    def load(cls, path: str | Path) -> WorldCalibrationProfile:
        input_path = Path(path)
        values = json.loads(input_path.read_text(encoding="utf-8"))
        if int(values.get("schema_version", 0)) != 1:
            raise ValueError("不支持的世界坐标标定配置版本")
        camera_values = values["camera"]
        camera = CameraCalibration(
            camera_values["camera_matrix"], camera_values["dist_coeffs"], tuple(camera_values["image_size"]),
            lens_model=str(camera_values.get("lens_model", "pinhole")),
            source_path=Path(camera_values["intrinsics_source"]).resolve() if camera_values.get("intrinsics_source") else None,
            quality={str(name): float(value) for name, value in camera_values.get("quality", {}).items()},
        )
        transform_values = values.get("camera_to_target")
        transform = None
        if transform_values:
            transform = RigidTransform.from_matrix(
                transform_values["matrix"],
                source_frame=str(transform_values["source_frame"]),
                target_frame=str(transform_values["target_frame"]),
            )
        homography_values = values.get("ground_homography")
        result = cls(
            camera,
            camera_to_target=transform,
            ground_homography=None if homography_values is None else GroundHomographyCalibration.from_dict(homography_values),
            target_frame=str(values.get("target_frame", "base")),
            schema_version=1,
            metadata=dict(values.get("metadata", {})),
            source_path=input_path.resolve(),
        )
        expected_id = values.get("profile_id")
        if expected_id and expected_id != result.profile_id:
            raise ValueError("世界坐标标定配置校验失败")
        return result

    def status(self, frame_size: tuple[int, int] | None = None) -> dict[str, Any]:
        transform = None if self.camera_to_target is None else self.camera_to_target.to_dict()
        mount_angles = None
        if self.camera_to_target is not None:
            forward = self.camera_to_target.rotation[:, 2]
            forward = forward / max(float(np.linalg.norm(forward)), 1e-12)
            yaw = math.degrees(math.atan2(float(forward[1]), float(forward[0])))
            downward_pitch = math.degrees(math.atan2(float(-forward[2]), max(float(np.linalg.norm(forward[:2])), 1e-12)))
            reference_right = np.cross(forward, np.asarray([0.0, 0.0, 1.0]))
            if np.linalg.norm(reference_right) > 1e-8:
                reference_right /= np.linalg.norm(reference_right)
                camera_right = self.camera_to_target.rotation[:, 0]
                roll = math.degrees(math.atan2(
                    float(np.dot(np.cross(reference_right, camera_right), forward)),
                    float(np.dot(reference_right, camera_right)),
                ))
            else:
                roll = 0.0
            mount_angles = {
                "yaw_deg": round(yaw, 6),
                "downward_pitch_deg": round(downward_pitch, 6),
                "roll_deg": round(roll, 6),
            }
        return {
            "available": True,
            "profile_id": self.profile_id,
            "source_path": None if self.source_path is None else str(self.source_path),
            "target_frame": self.target_frame,
            "intrinsics": self.camera.status(),
            "matches_frame": None if frame_size is None else self.camera.matches_size(frame_size),
            "camera_to_target": transform,
            "camera_height_m": None if self.camera_to_target is None else round(float(self.camera_to_target.translation[2]), 6),
            "mount_angles": mount_angles,
            "ground_homography": None if self.ground_homography is None else self.ground_homography.to_dict(),
            "can_measure_ground": self.camera_to_target is not None or self.ground_homography is not None,
            "metadata": self.metadata,
        }
