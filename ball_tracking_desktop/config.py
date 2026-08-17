"""Small, hardware-oriented configuration layer for the desktop runner."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gimbal_comm.config import default_serial_port

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(slots=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 60
    backend: str = "opencv"
    calibration_path: str = "camera_calibration_page/outputs/calibration_result.npz"
    require_calibration: bool = True
    allow_calibration_scale: bool = True
    synthetic: bool = False


@dataclass(slots=True)
class PreprocessConfig:
    roi_enabled: bool = False
    roi_x: int = 0
    roi_y: int = 0
    roi_width: int = 0
    roi_height: int = 0
    background_enabled: bool = False
    background_path: str = ""
    gamma_enabled: bool = False
    gamma: float = 1.0
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8


@dataclass(slots=True)
class ModelConfig:
    model_path: str = "ball_tracking_page/models/balls_ncnn_model"
    image_size: int = 512
    confidence: float = 0.35
    iou_threshold: float = 0.70
    mode: str = "balanced"
    detection_interval: int = 2
    track_scale: float = 0.5
    ncnn_threads: int = 2
    ncnn_backend: str = "cpp"
    circle_backend: str = "cpp"


@dataclass(slots=True)
class ControlConfig:
    enabled: bool = False
    dry_run: bool = True
    port: str = field(default_factory=default_serial_port)
    baudrate: int = 115200
    output_hz: float = 50.0
    stale_after_seconds: float = 0.08
    angle_scale_deg: float = 1.0
    gz_scale_dps: float = 1.0
    motor_r_velocity: int = 0
    motor_l_velocity: int = 0
    min_confidence: float = 0.35
    deadband: float = 0.03
    invert_pan: bool = False
    invert_tilt: bool = False
    laser_authorized: bool = False


@dataclass(slots=True)
class DisplayConfig:
    window_name: str = "Ball Tracking Desktop"
    panel_width: int = 640
    wait_ms: int = 1


@dataclass(slots=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)

    def validate(self) -> None:
        if self.camera.width <= 0 or self.camera.height <= 0 or self.camera.fps <= 0:
            raise ValueError("camera width, height and fps must be positive")
        if self.model.mode not in ("performance", "balanced", "precision"):
            raise ValueError("model mode must be performance, balanced, or precision")
        if self.model.ncnn_backend != "cpp" or self.model.circle_backend != "cpp":
            raise ValueError("desktop template requires cpp NCNN and circle backends")
        if self.model.image_size <= 0 or self.model.ncnn_threads <= 0:
            raise ValueError("model image_size and ncnn_threads must be positive")
        if not 0 <= self.model.confidence <= 1 or not 0 <= self.model.iou_threshold <= 1:
            raise ValueError("model confidence and iou_threshold must be within [0, 1]")
        if self.preprocess.gamma <= 0 or self.preprocess.clahe_clip_limit <= 0:
            raise ValueError("preprocess gamma and CLAHE clip limit must be positive")
        if self.preprocess.clahe_tile_grid <= 0:
            raise ValueError("CLAHE tile grid must be positive")
        if not 0 <= self.control.min_confidence <= 1:
            raise ValueError("control min_confidence must be within [0, 1]")
        if not 0 <= self.control.deadband <= 1:
            raise ValueError("control deadband must be within [0, 1]")
        if self.control.output_hz <= 0 or self.control.stale_after_seconds <= 0:
            raise ValueError("control output_hz and stale_after_seconds must be positive")
        if self.display.panel_width <= 0 or self.display.wait_ms < 0:
            raise ValueError("display dimensions must be valid")


def _from_mapping(values: dict[str, Any]) -> AppConfig:
    config = AppConfig(
        camera=CameraConfig(**values.get("camera", {})),
        preprocess=PreprocessConfig(**values.get("preprocess", {})),
        model=ModelConfig(**values.get("model", {})),
        control=ControlConfig(**values.get("control", {})),
        display=DisplayConfig(**values.get("display", {})),
    )
    config.validate()
    return config


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load JSON configuration; paths inside it are relative to the project root."""
    config_path = Path(path) if path is not None else Path(__file__).with_name("config") / "default.json"
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"desktop config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    if not isinstance(values, dict):
        raise ValueError("desktop config must be a JSON object")
    return _from_mapping(values)


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


__all__ = ["AppConfig", "CameraConfig", "ControlConfig", "DisplayConfig", "ModelConfig",
           "PreprocessConfig", "PROJECT_ROOT", "load_config", "resolve_path"]
