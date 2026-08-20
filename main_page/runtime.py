"""Validated runtime configuration shared by CLI and WSGI deployments."""

from __future__ import annotations

import argparse
import os
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, TypeVar

from gimbal_comm.config import default_serial_port

from .paths import default_data_dir

T = TypeVar("T")


def default_camera_backend(system: str | None = None) -> str:
    """Choose a backend that is available on the current desktop platform."""

    current_system = platform.system() if system is None else system
    return "opencv" if current_system in {"Windows", "Darwin"} else "picamera2"


def _value(name: str, default: T, cast: Callable[[str], T]) -> T:
    raw = os.getenv(name)
    return default if raw is None else cast(raw.strip())


def _boolean(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} 必须是 true/false")


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    host: str = "127.0.0.1"
    port: int = 5000
    server: str = "auto"
    camera_index: int = 0
    camera_backend: str = default_camera_backend()
    width: int = 1280
    height: int = 720
    camera_fps: float = 60.0
    detect_every: int = 4
    synthetic: bool = False
    demo: bool = False
    data_dir: str = ""
    video_source_type: str = "local"
    video_source_uri: str = ""
    video_rtsp_transport: str = "tcp"
    video_udp_format: str = "mpegts"
    video_file_loop: bool = False
    video_file_fast: bool = False
    video_open_timeout: float = 5.0
    video_stall_timeout: float = 1.5
    video_max_frame_age_ms: float = 1000.0
    world_calibration: str = "camera_calibration_page/outputs/calibration_result.npz"
    world_profile: str = "world_measurement_page/profiles/default.json"
    tracking_model: str | None = None
    tracking_mode: str = "balanced"
    tracking_detection_interval: int = 2
    tracking_track_scale: float = 0.5
    tracking_ncnn_backend: str = "ultralytics"
    tracking_ncnn_threads: int = 2
    tracking_circle_backend: str = "python"
    aiming_calibration: str = "camera_calibration_page/outputs/calibration_result.npz"
    aiming_laser_reference: str = "aiming_target_page/config/laser_reference.json"
    aiming_require_calibration: bool = True
    gimbal_port: str = ""
    gimbal_baudrate: int = 115200
    gimbal_heartbeat: float = 0.10
    gimbal_link_timeout: float = 0.50
    gimbal_output_hz: float = 50.0
    gimbal_stale_after: float = 0.08

    def __post_init__(self) -> None:
        if not self.data_dir:
            object.__setattr__(self, "data_dir", str(default_data_dir()))
        if self.demo:
            object.__setattr__(self, "host", "127.0.0.1")
            object.__setattr__(self, "server", "development")
            object.__setattr__(self, "camera_backend", "opencv")
            object.__setattr__(self, "synthetic", True)
            object.__setattr__(self, "video_source_type", "local")
            object.__setattr__(self, "video_source_uri", "")
            object.__setattr__(self, "tracking_model", None)
            object.__setattr__(self, "gimbal_port", "demo://in-process")
        if not self.gimbal_port:
            object.__setattr__(self, "gimbal_port", default_serial_port())
        self.validate()

    @classmethod
    def from_env(cls) -> RuntimeSettings:
        tracking_model = os.getenv("COMMON_VISION_TRACKING_MODEL") or None
        return cls(
            host=os.getenv("COMMON_VISION_HOST", "127.0.0.1").strip(),
            port=_value("COMMON_VISION_PORT", 5000, int),
            server=os.getenv("COMMON_VISION_SERVER", "auto").strip().lower(),
            camera_index=_value("COMMON_VISION_CAMERA_INDEX", 0, int),
            camera_backend=os.getenv("COMMON_VISION_CAMERA_BACKEND", default_camera_backend()).strip().lower(),
            width=_value("COMMON_VISION_CAMERA_WIDTH", 1280, int),
            height=_value("COMMON_VISION_CAMERA_HEIGHT", 720, int),
            camera_fps=_value("COMMON_VISION_CAMERA_FPS", 60.0, float),
            detect_every=_value("COMMON_VISION_DETECT_EVERY", 4, int),
            synthetic=_boolean("COMMON_VISION_SYNTHETIC", False),
            demo=False,
            data_dir=os.getenv("COMMON_VISION_DATA_DIR", str(default_data_dir())).strip(),
            video_source_type=os.getenv("COMMON_VISION_VIDEO_SOURCE_TYPE", "local").strip().lower(),
            video_source_uri=os.getenv("COMMON_VISION_VIDEO_SOURCE_URI", "").strip(),
            video_rtsp_transport=os.getenv("COMMON_VISION_VIDEO_RTSP_TRANSPORT", "tcp").strip().lower(),
            video_udp_format=os.getenv("COMMON_VISION_VIDEO_UDP_FORMAT", "mpegts").strip().lower(),
            video_file_loop=_boolean("COMMON_VISION_VIDEO_FILE_LOOP", False),
            video_file_fast=_boolean("COMMON_VISION_VIDEO_FILE_FAST", False),
            video_open_timeout=_value("COMMON_VISION_VIDEO_OPEN_TIMEOUT", 5.0, float),
            video_stall_timeout=_value("COMMON_VISION_VIDEO_STALL_TIMEOUT", 1.5, float),
            video_max_frame_age_ms=_value("COMMON_VISION_VIDEO_MAX_FRAME_AGE_MS", 1000.0, float),
            world_calibration=os.getenv("COMMON_VISION_WORLD_CALIBRATION", "camera_calibration_page/outputs/calibration_result.npz").strip(),
            world_profile=os.getenv("COMMON_VISION_WORLD_PROFILE", "world_measurement_page/profiles/default.json").strip(),
            tracking_model=tracking_model.strip() if tracking_model else None,
            tracking_mode=os.getenv("COMMON_VISION_TRACKING_MODE", "balanced").strip().lower(),
            tracking_detection_interval=_value("COMMON_VISION_TRACKING_DETECTION_INTERVAL", 2, int),
            tracking_track_scale=_value("COMMON_VISION_TRACKING_TRACK_SCALE", 0.5, float),
            tracking_ncnn_backend=os.getenv("COMMON_VISION_TRACKING_NCNN_BACKEND", "ultralytics").strip().lower(),
            tracking_ncnn_threads=_value("COMMON_VISION_TRACKING_NCNN_THREADS", 2, int),
            tracking_circle_backend=os.getenv("COMMON_VISION_TRACKING_CIRCLE_BACKEND", "python").strip().lower(),
            aiming_calibration=os.getenv("COMMON_VISION_AIMING_CALIBRATION", "camera_calibration_page/outputs/calibration_result.npz").strip(),
            aiming_laser_reference=os.getenv("COMMON_VISION_AIMING_LASER_REFERENCE", "aiming_target_page/config/laser_reference.json").strip(),
            aiming_require_calibration=_boolean("COMMON_VISION_AIMING_REQUIRE_CALIBRATION", True),
            gimbal_port=os.getenv("COMMON_VISION_GIMBAL_PORT", default_serial_port()).strip(),
            gimbal_baudrate=_value("COMMON_VISION_GIMBAL_BAUDRATE", 115200, int),
            gimbal_heartbeat=_value("COMMON_VISION_GIMBAL_HEARTBEAT", 0.10, float),
            gimbal_link_timeout=_value("COMMON_VISION_GIMBAL_LINK_TIMEOUT", 0.50, float),
            gimbal_output_hz=_value("COMMON_VISION_GIMBAL_OUTPUT_HZ", 50.0, float),
            gimbal_stale_after=_value("COMMON_VISION_GIMBAL_STALE_AFTER", 0.08, float),
        )

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> RuntimeSettings:
        names = cls.__dataclass_fields__.keys()
        return cls(**{name: getattr(args, name) for name in names})

    def validate(self) -> None:
        choices = {
            "server": (self.server, {"auto", "waitress", "development"}),
            "camera_backend": (self.camera_backend, {"opencv", "picamera2"}),
            "video_source_type": (self.video_source_type, {"local", "file", "rtsp", "mjpeg", "udp"}),
            "video_rtsp_transport": (self.video_rtsp_transport, {"tcp", "udp"}),
            "video_udp_format": (self.video_udp_format, {"mpegts", "h264", "hevc", "rtp_sdp"}),
            "tracking_mode": (self.tracking_mode, {"performance", "balanced", "precision"}),
            "tracking_ncnn_backend": (self.tracking_ncnn_backend, {"ultralytics", "cpp"}),
            "tracking_circle_backend": (self.tracking_circle_backend, {"python", "cpp"}),
        }
        for name, (value, allowed) in choices.items():
            if value not in allowed:
                raise ValueError(f"{name} 无效，可选值：{', '.join(sorted(allowed))}")
        if not self.host:
            raise ValueError("host 不能为空")
        if not str(self.data_dir).strip():
            raise ValueError("data_dir 不能为空")
        if not 1 <= self.port <= 65535:
            raise ValueError("port 必须在 1~65535 之间")
        if self.camera_index < 0 or self.width < 160 or self.height < 120:
            raise ValueError("相机索引或分辨率无效")
        if not 0.1 <= self.camera_fps <= 240:
            raise ValueError("camera_fps 必须在 0.1~240 之间")
        if self.detect_every < 1 or self.tracking_detection_interval < 1:
            raise ValueError("检测间隔必须大于 0")
        if not 0.01 <= self.tracking_track_scale <= 1.0:
            raise ValueError("tracking_track_scale 必须在 0.01~1.0 之间")
        if self.tracking_ncnn_threads < 1:
            raise ValueError("tracking_ncnn_threads 必须大于 0")
        positive = {
            "video_open_timeout": self.video_open_timeout,
            "video_stall_timeout": self.video_stall_timeout,
            "video_max_frame_age_ms": self.video_max_frame_age_ms,
            "gimbal_heartbeat": self.gimbal_heartbeat,
            "gimbal_link_timeout": self.gimbal_link_timeout,
            "gimbal_output_hz": self.gimbal_output_hz,
            "gimbal_stale_after": self.gimbal_stale_after,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} 必须大于 0")
        if not 1200 <= self.gimbal_baudrate <= 4_000_000:
            raise ValueError("gimbal_baudrate 无效")
        if self.video_source_type != "local" and not self.video_source_uri:
            raise ValueError("非本地视频源必须设置 video_source_uri")

    def public(self) -> dict[str, Any]:
        values = asdict(self)
        values["video_source_uri"] = "configured" if self.video_source_uri else ""
        return values


def argument_parser(defaults: RuntimeSettings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Common Vision Studio 视觉控制平台")
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    parser.add_argument("--server", choices=("auto", "waitress", "development"), default=defaults.server)
    parser.add_argument("--camera-index", type=int, default=defaults.camera_index)
    parser.add_argument("--camera-backend", choices=("opencv", "picamera2"), default=defaults.camera_backend)
    parser.add_argument("--width", type=int, default=defaults.width)
    parser.add_argument("--height", type=int, default=defaults.height)
    parser.add_argument("--camera-fps", type=float, default=defaults.camera_fps)
    parser.add_argument("--detect-every", type=int, default=defaults.detect_every)
    parser.add_argument("--synthetic", action=argparse.BooleanOptionalAction, default=defaults.synthetic)
    parser.add_argument("--demo", action="store_true", help="以安全、无硬件的模拟模式启动")
    parser.add_argument("--data-dir", default=defaults.data_dir, help="运行数据根目录")
    parser.add_argument("--video-source-type", choices=("local", "file", "rtsp", "mjpeg", "udp"), default=defaults.video_source_type)
    parser.add_argument("--video-source-uri", default=defaults.video_source_uri)
    parser.add_argument("--video-rtsp-transport", choices=("tcp", "udp"), default=defaults.video_rtsp_transport)
    parser.add_argument("--video-udp-format", choices=("mpegts", "h264", "hevc", "rtp_sdp"), default=defaults.video_udp_format)
    parser.add_argument("--video-file-loop", action=argparse.BooleanOptionalAction, default=defaults.video_file_loop)
    parser.add_argument("--video-file-fast", action=argparse.BooleanOptionalAction, default=defaults.video_file_fast)
    parser.add_argument("--video-open-timeout", type=float, default=defaults.video_open_timeout)
    parser.add_argument("--video-stall-timeout", type=float, default=defaults.video_stall_timeout)
    parser.add_argument("--video-max-frame-age-ms", type=float, default=defaults.video_max_frame_age_ms)
    parser.add_argument("--world-calibration", default=defaults.world_calibration)
    parser.add_argument("--world-profile", default=defaults.world_profile)
    parser.add_argument("--tracking-model", default=defaults.tracking_model)
    parser.add_argument("--tracking-mode", choices=("performance", "balanced", "precision"), default=defaults.tracking_mode)
    parser.add_argument("--tracking-detection-interval", type=int, default=defaults.tracking_detection_interval)
    parser.add_argument("--tracking-track-scale", type=float, default=defaults.tracking_track_scale)
    parser.add_argument("--tracking-ncnn-backend", choices=("ultralytics", "cpp"), default=defaults.tracking_ncnn_backend)
    parser.add_argument("--tracking-ncnn-threads", type=int, default=defaults.tracking_ncnn_threads)
    parser.add_argument("--tracking-circle-backend", choices=("python", "cpp"), default=defaults.tracking_circle_backend)
    parser.add_argument("--aiming-calibration", default=defaults.aiming_calibration)
    parser.add_argument("--aiming-laser-reference", default=defaults.aiming_laser_reference)
    parser.add_argument("--aiming-require-calibration", action=argparse.BooleanOptionalAction, default=defaults.aiming_require_calibration)
    parser.add_argument("--gimbal-port", default=defaults.gimbal_port)
    parser.add_argument("--gimbal-baudrate", type=int, default=defaults.gimbal_baudrate)
    parser.add_argument("--gimbal-heartbeat", type=float, default=defaults.gimbal_heartbeat)
    parser.add_argument("--gimbal-link-timeout", type=float, default=defaults.gimbal_link_timeout)
    parser.add_argument("--gimbal-output-hz", type=float, default=defaults.gimbal_output_hz)
    parser.add_argument("--gimbal-stale-after", type=float, default=defaults.gimbal_stale_after)
    return parser
