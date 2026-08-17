"""视频源配置、帧和状态模型。"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import numpy as np

SOURCE_KINDS = ("local", "file", "rtsp", "mjpeg", "udp")
UDP_FORMATS = ("mpegts", "h264", "hevc", "rtp_sdp")


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off", ""}:
            return False
    return bool(value)


def redact_uri(uri: str) -> str:
    """Return a status-safe URI without credentials or query secrets."""
    value = str(uri or "").strip()
    if not value:
        return ""
    parsed = urlsplit(value)
    if not parsed.scheme or parsed.scheme.lower() == "file":
        return value
    hostname = parsed.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    port = f":{parsed.port}" if parsed.port is not None else ""
    credentials = "***@" if parsed.username is not None or parsed.password is not None else ""
    return urlunsplit((parsed.scheme, f"{credentials}{hostname}{port}", parsed.path, "", ""))


@dataclass(slots=True)
class VideoSourceSettings:
    kind: str = "local"
    uri: str = ""
    rtsp_transport: str = "tcp"
    udp_format: str = "mpegts"
    file_loop: bool = False
    file_realtime: bool = True
    open_timeout_seconds: float = 5.0
    stall_timeout_seconds: float = 1.5
    reconnect_initial_seconds: float = 0.5
    reconnect_max_seconds: float = 10.0
    expected_fps: float = 0.0
    output_width: int = 0
    output_height: int = 0
    output_fps: float = 0.0
    preview_fps: float = 12.0
    max_frame_age_ms: float = 1000.0

    def validate(self) -> None:
        self.kind = str(self.kind).strip().lower()
        self.uri = str(self.uri).strip()
        self.rtsp_transport = str(self.rtsp_transport).strip().lower()
        self.udp_format = str(self.udp_format).strip().lower()
        if self.kind not in SOURCE_KINDS:
            raise ValueError(f"kind 必须是 {', '.join(SOURCE_KINDS)}")
        if self.kind != "local" and not self.uri:
            raise ValueError("非本地视频源必须提供 uri")
        if self.kind == "local":
            self.uri = ""
        elif self.kind == "rtsp" and urlsplit(self.uri).scheme.lower() not in {"rtsp", "rtsps"}:
            raise ValueError("RTSP 地址必须使用 rtsp:// 或 rtsps://")
        elif self.kind == "mjpeg" and urlsplit(self.uri).scheme.lower() not in {"http", "https"}:
            raise ValueError("MJPEG 地址必须使用 http:// 或 https://")
        elif self.kind == "udp" and self.udp_format != "rtp_sdp" and urlsplit(self.uri).scheme.lower() not in {"udp", "rtp"}:
            raise ValueError("UDP 地址必须使用 udp:// 或 rtp://")
        if self.rtsp_transport not in {"tcp", "udp"}:
            raise ValueError("rtsp_transport 必须是 tcp 或 udp")
        if self.udp_format not in UDP_FORMATS:
            raise ValueError(f"udp_format 必须是 {', '.join(UDP_FORMATS)}")
        finite_positive = {
            "open_timeout_seconds": self.open_timeout_seconds,
            "stall_timeout_seconds": self.stall_timeout_seconds,
            "reconnect_initial_seconds": self.reconnect_initial_seconds,
            "reconnect_max_seconds": self.reconnect_max_seconds,
            "preview_fps": self.preview_fps,
            "max_frame_age_ms": self.max_frame_age_ms,
        }
        for name, value in finite_positive.items():
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} 必须大于 0")
        if self.reconnect_max_seconds < self.reconnect_initial_seconds:
            raise ValueError("reconnect_max_seconds 不能小于 reconnect_initial_seconds")
        for name, value in {
            "expected_fps": self.expected_fps,
            "output_fps": self.output_fps,
        }.items():
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} 不能小于 0")
        for name, value in {"output_width": self.output_width, "output_height": self.output_height}.items():
            if int(value) < 0:
                raise ValueError(f"{name} 不能小于 0")
        if bool(self.output_width) != bool(self.output_height):
            raise ValueError("output_width 和 output_height 必须同时设置或同时为 0")

    @classmethod
    def from_mapping(
        cls,
        values: dict[str, Any],
        current: VideoSourceSettings | None = None,
    ) -> VideoSourceSettings:
        base = asdict(current or cls())
        base.update({key: value for key, value in values.items() if key in base})
        base["file_loop"] = _as_bool(base.get("file_loop"), False)
        base["file_realtime"] = _as_bool(base.get("file_realtime"), True)
        for name in (
            "open_timeout_seconds", "stall_timeout_seconds", "reconnect_initial_seconds",
            "reconnect_max_seconds", "expected_fps", "output_fps", "preview_fps",
            "max_frame_age_ms",
        ):
            base[name] = float(base[name])
        for name in ("output_width", "output_height"):
            base[name] = int(base[name])
        settings = cls(**base)
        settings.validate()
        return settings

    @property
    def source_id(self) -> str:
        if self.kind == "local":
            return "local-camera"
        digest = hashlib.sha256(self.uri.encode("utf-8", errors="replace")).hexdigest()[:12]
        return f"{self.kind}-{digest}"

    def to_dict(self, *, redact: bool = True) -> dict[str, Any]:
        values = asdict(self)
        if redact:
            values["uri"] = redact_uri(self.uri)
        values["source_id"] = self.source_id
        return values


@dataclass(slots=True)
class SourceInfo:
    width: int
    height: int
    fps: float = 0.0
    codec: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SourceFrame:
    image: np.ndarray
    received_monotonic: float
    source_pts_seconds: float | None = None


@dataclass(slots=True)
class FramePacket:
    frame_id: int
    source_id: str
    source_generation: int
    received_monotonic: float
    wall_timestamp: float
    image: np.ndarray
    source_pts_seconds: float | None = None

    def age_ms(self, now: float) -> float:
        return max(0.0, (now - self.received_monotonic) * 1000.0)
