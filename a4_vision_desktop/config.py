from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from gimbal_comm.config import default_serial_port

ROOT = Path(__file__).resolve().parent
PROFILE_DIR = ROOT / "profiles"


@dataclass(slots=True)
class CameraConfig:
    backend: str = "opencv"
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: float = 60.0

    def validate(self) -> None:
        if self.backend not in {"opencv", "picamera2"}:
            raise ValueError("摄像头后端必须是 opencv 或 picamera2")
        if self.index < 0 or self.width < 1 or self.height < 1 or self.fps <= 0:
            raise ValueError("摄像头参数无效")


@dataclass(slots=True)
class PreprocessConfig:
    roi_enabled: bool = False
    roi_x: int = 0
    roi_y: int = 0
    roi_width: int = 0
    roi_height: int = 0
    background_enabled: bool = False
    background_sigma: float = 21.0
    background_offset: float = 0.0
    gamma_enabled: bool = False
    gamma: float = 1.0
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8

    def validate(self) -> None:
        if min(self.roi_x, self.roi_y, self.roi_width, self.roi_height) < 0:
            raise ValueError("ROI 参数不能为负数")
        if self.background_sigma <= 0 or not 0.1 <= self.gamma <= 4.0:
            raise ValueError("背景校正或 Gamma 参数无效")
        if self.clahe_clip_limit <= 0 or self.clahe_grid_size < 2:
            raise ValueError("CLAHE 参数无效")


@dataclass(slots=True)
class GimbalConfig:
    enabled: bool = False
    port: str = field(default_factory=default_serial_port)
    baudrate: int = 115200
    connect_timeout_seconds: float = 3.0
    angle_scale_deg: float = 1.0
    gz_scale_dps: float = 1.0
    motor_r_target_velocity: int = 0
    motor_l_target_velocity: int = 0
    laser_on: bool = False
    laser_authorized: bool = False

    def validate(self) -> None:
        if not self.port or self.baudrate <= 0:
            raise ValueError("串口参数无效")
        if self.connect_timeout_seconds <= 0 or self.angle_scale_deg < 0 or self.gz_scale_dps < 0:
            raise ValueError("云台控制比例或连接超时无效")
        for name in ("motor_r_target_velocity", "motor_l_target_velocity"):
            if not -32768 <= int(getattr(self, name)) <= 32767:
                raise ValueError(f"{name} 超出 int16 范围")


@dataclass(slots=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    gimbal: GimbalConfig = field(default_factory=GimbalConfig)
    calibration_path: Path = PROFILE_DIR / "camera_calibration.npz"
    laser_reference_path: Path = PROFILE_DIR / "laser_reference.json"
    mode: str = "center"
    laser_detection_enabled: bool = False
    allow_reference_fallback: bool = False
    allow_uncalibrated_control: bool = False
    require_fresh_target: bool = True

    def validate(self) -> None:
        self.camera.validate()
        self.preprocess.validate()
        self.gimbal.validate()
        if self.mode not in {"center", "ring_time"}:
            raise ValueError("mode 必须是 center 或 ring_time")
