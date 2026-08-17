"""Production HTTP, observability, security, and service lifecycle support."""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from flask import Flask, Response, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from .version import PRODUCT_NAME, __version__

REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
URI_CREDENTIALS = re.compile(r"(://)[^/@\s]+@")
QUERY_SECRETS = re.compile(r"([?&](?:access_token|api_key|key|password|secret|sig|token)=)[^&\s]+", re.IGNORECASE)
PUBLIC_PATHS = frozenset({"/healthz", "/readyz"})
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

MODULES: tuple[dict[str, str], ...] = (
    {"key": "camera_calibration", "group": "采集与标定", "title": "相机标定", "description": "棋盘格采集、内参计算与畸变验证", "href": "/camera-calibration/", "mark": "标"},
    {"key": "camera_capture", "group": "采集与标定", "title": "相机采集", "description": "分辨率、帧率、曝光、延迟与丢帧诊断", "href": "/camera-capture/", "mark": "采"},
    {"key": "video_source", "group": "采集与标定", "title": "视频源管理", "description": "USB、文件、RTSP、MJPEG 与 UDP 热切换", "href": "/video-source/", "mark": "源"},
    {"key": "image_preprocess", "group": "视觉算法", "title": "图像预处理", "description": "ROI、背景校正、Gamma 与 CLAHE 调试", "href": "/image-preprocess/", "mark": "预"},
    {"key": "world_measurement", "group": "视觉算法", "title": "世界坐标测量", "description": "像素到车辆或场地坐标、距离与姿态", "href": "/world-measurement/", "mark": "测"},
    {"key": "target_recognition", "group": "视觉算法", "title": "通用目标识别", "description": "颜色、轮廓、字符、二维码、标志与 YOLO", "href": "/target-recognition/", "mark": "识"},
    {"key": "vehicle_navigation", "group": "任务执行", "title": "车辆导航", "description": "引导线、航向、曲率、路口与丢线恢复", "href": "/vehicle-navigation/", "mark": "导"},
    {"key": "ball_tracking", "group": "任务执行", "title": "钢球检测追踪", "description": "YOLO、光流与圆拟合的低延迟追踪", "href": "/ball-tracking/", "mark": "球"},
    {"key": "aiming_target", "group": "任务执行", "title": "A4 靶纸瞄准", "description": "靶框检测、目标规划与控制量诊断", "href": "/aiming-target/", "mark": "瞄"},
    {"key": "gimbal_control", "group": "控制与运维", "title": "云台通信", "description": "串口心跳、遥测、输出授权与硬件急停", "href": "/gimbal-comm/", "mark": "控"},
    {"key": "record_replay", "group": "控制与运维", "title": "录制与回放", "description": "同步记录、离线复跑、参数快照与对比", "href": "/record-replay/", "mark": "录"},
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} 必须是 true/false")


def _csv(name: str) -> tuple[str, ...]:
    return tuple(value.strip() for value in os.getenv(name, "").split(",") if value.strip())


@dataclass(frozen=True, slots=True)
class PlatformSettings:
    """Application-wide settings that are safe to load before hardware starts."""

    product_name: str = PRODUCT_NAME
    version: str = __version__
    environment: str = "production"
    access_username: str = "admin"
    access_token: str | None = None
    allowed_origins: tuple[str, ...] = ()
    trusted_hosts: tuple[str, ...] = ()
    max_content_length: int = 64 * 1024 * 1024
    force_https_headers: bool = False
    access_log: bool = True
    json_logs: bool = True

    def __post_init__(self) -> None:
        if self.environment not in {"demo", "development", "test", "production"}:
            raise ValueError("environment 必须是 demo、development、test 或 production")
        if not self.product_name.strip():
            raise ValueError("product_name 不能为空")
        if not self.access_username.strip():
            raise ValueError("access_username 不能为空")
        for name, value in (("product_name", self.product_name), ("access_username", self.access_username)):
            if len(value) > 80 or any(ord(character) < 32 for character in value):
                raise ValueError(f"{name} 包含非法字符或长度超过 80")
        if not 1024 <= int(self.max_content_length) <= 1024 * 1024 * 1024:
            raise ValueError("max_content_length 必须在 1 KiB 到 1 GiB 之间")
        if self.access_token is not None and len(self.access_token) < 12:
            raise ValueError("COMMON_VISION_ACCESS_TOKEN 至少需要 12 个字符")

    @classmethod
    def from_env(cls) -> PlatformSettings:
        max_upload_mb = int(os.getenv("COMMON_VISION_MAX_UPLOAD_MB", "64"))
        return cls(
            product_name=os.getenv("COMMON_VISION_PRODUCT_NAME", PRODUCT_NAME).strip(),
            version=os.getenv("COMMON_VISION_VERSION", __version__).strip(),
            environment=os.getenv("COMMON_VISION_ENV", "production").strip().lower(),
            access_username=os.getenv("COMMON_VISION_ACCESS_USERNAME", "admin").strip(),
            access_token=os.getenv("COMMON_VISION_ACCESS_TOKEN") or None,
            allowed_origins=_csv("COMMON_VISION_ALLOWED_ORIGINS"),
            trusted_hosts=_csv("COMMON_VISION_TRUSTED_HOSTS"),
            max_content_length=max_upload_mb * 1024 * 1024,
            force_https_headers=_env_bool("COMMON_VISION_FORCE_HTTPS", False),
            access_log=_env_bool("COMMON_VISION_ACCESS_LOG", True),
            json_logs=os.getenv("COMMON_VISION_LOG_FORMAT", "json").strip().lower() == "json",
        )

    def public(self) -> dict[str, Any]:
        return {
            "product_name": self.product_name,
            "version": self.version,
            "environment": self.environment,
            "authentication_enabled": bool(self.access_token),
            "max_upload_mb": round(self.max_content_length / (1024 * 1024), 2),
        }


class RequestMetrics:
    def __init__(self) -> None:
        self.started_monotonic = time.monotonic()
        self._lock = threading.Lock()
        self.requests = 0
        self.errors = 0
        self.in_flight = 0
        self.total_duration_seconds = 0.0
        self.status_codes: Counter[int] = Counter()

    def begin(self) -> None:
        with self._lock:
            self.in_flight += 1

    def finish(self, status_code: int, duration: float) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)
            self.requests += 1
            self.errors += int(status_code >= 500)
            self.total_duration_seconds += max(0.0, duration)
            self.status_codes[int(status_code)] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            requests = self.requests
            return {
                "uptime_seconds": round(time.monotonic() - self.started_monotonic, 3),
                "requests_total": requests,
                "errors_total": self.errors,
                "in_flight": self.in_flight,
                "average_duration_ms": round(self.total_duration_seconds * 1000 / requests, 3) if requests else 0.0,
                "status_codes": {str(key): value for key, value in sorted(self.status_codes.items())},
            }


class ServiceRuntime:
    """Own service references and close each physical resource exactly once."""

    CLOSE_ORDER = (
        ("record_replay", "close"),
        ("target_recognition", "close"),
        ("vehicle_navigation", "close"),
        ("world_measurement", "close"),
        ("ball_tracking", "stop"),
        ("aiming_target", "stop"),
        ("gimbal_control", "stop"),
        ("camera_calibration", "stop"),
        ("video_source", "shutdown"),
    )

    def __init__(self, services: Mapping[str, Any], logger: logging.Logger) -> None:
        self.services = dict(services)
        self.logger = logger
        self._lock = threading.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        seen: set[int] = set()
        for name, method_name in self.CLOSE_ORDER:
            service = self.services.get(name)
            if service is None or id(service) in seen:
                continue
            seen.add(id(service))
            method = getattr(service, method_name, None)
            if not callable(method):
                continue
            try:
                method()
            except Exception:
                self.logger.exception("service_shutdown_failed service=%s", name)


def configure_logging(settings: PlatformSettings) -> None:
    level_name = os.getenv("COMMON_VISION_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=level, format="%(message)s" if settings.json_logs else "%(asctime)s %(levelname)s %(name)s %(message)s")
    root.setLevel(level)


def _request_id() -> str:
    supplied = request.headers.get("X-Request-ID", "").strip()
    return supplied if REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex


def _authorized(settings: PlatformSettings) -> bool:
    if not settings.access_token:
        return True
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer "):
        return hmac.compare_digest(header[7:].strip(), settings.access_token)
    authorization = request.authorization
    if authorization and authorization.type.lower() == "basic":
        username_ok = hmac.compare_digest(authorization.username or "", settings.access_username)
        password_ok = hmac.compare_digest(authorization.password or "", settings.access_token)
        return username_ok and password_ok
    return False


def _canonical_origin(value: str) -> str | None:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def _origin_allowed(settings: PlatformSettings) -> bool:
    if request.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
        return False
    origin = request.headers.get("Origin") or request.headers.get("Referer")
    if not origin:
        return True
    candidate = _canonical_origin(origin)
    if candidate is None:
        return False
    same_origin = _canonical_origin(request.host_url)
    configured = {_canonical_origin(value) for value in settings.allowed_origins}
    return candidate == same_origin or candidate in configured


def _safe_text(value: Any, limit: int = 240) -> str | None:
    if value in (None, ""):
        return None
    text = str(value).replace("\n", " ")
    text = URI_CREDENTIALS.sub(r"\1***@", text)
    text = QUERY_SECRETS.sub(r"\1***", text)
    return text[:limit]


def _compact_status(service: Any) -> dict[str, Any]:
    try:
        raw = service.status() if callable(getattr(service, "status", None)) else {}
        if not isinstance(raw, dict):
            raw = {}
        running = bool(raw.get("running", raw.get("recording", False)))
        error = raw.get("last_error") or raw.get("camera_error") or raw.get("error")
        state = raw.get("state") or raw.get("source_state") or ("running" if running else "idle")
        if raw.get("model_exists") is False:
            return {
                "ok": False,
                "running": running,
                "state": "blocked",
                "detail": "缺少任务模型，请按部署文档安装后再启动该模块",
            }
        return {
            "ok": not bool(error),
            "running": running,
            "state": _safe_text(state, 64) or "idle",
            "detail": _safe_text(error),
        }
    except Exception as exc:  # noqa: BLE001 - one module must not break system health.
        return {"ok": False, "running": False, "state": "error", "detail": _safe_text(exc)}


def _module_snapshot(runtime: ServiceRuntime) -> list[dict[str, Any]]:
    return [
        {**metadata, **_compact_status(runtime.services.get(metadata["key"]))}
        for metadata in MODULES
    ]


def _error_payload(status: int, code: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "error": {"code": code, "message": message, "request_id": getattr(g, "request_id", None)},
    }


def register_platform(app: Flask, settings: PlatformSettings, services: Mapping[str, Any]) -> ServiceRuntime:
    """Apply production defaults and register process-level operational APIs."""

    app.config.update(
        MAX_CONTENT_LENGTH=settings.max_content_length,
        JSON_AS_ASCII=False,
        JSON_SORT_KEYS=False,
        SEND_FILE_MAX_AGE_DEFAULT=3600,
    )
    if settings.trusted_hosts:
        app.config["TRUSTED_HOSTS"] = list(settings.trusted_hosts)

    metrics = RequestMetrics()
    runtime = ServiceRuntime(services, app.logger)
    app.extensions["common_vision_settings"] = settings
    app.extensions["common_vision_metrics"] = metrics
    app.extensions["common_vision_runtime"] = runtime
    app.extensions["common_vision_services"] = runtime.services

    @app.before_request
    def platform_before_request() -> Response | None:
        g.request_id = _request_id()
        g.request_started_monotonic = time.monotonic()
        metrics.begin()
        if request.path not in PUBLIC_PATHS and not _authorized(settings):
            response = jsonify(_error_payload(401, "authentication_required", "需要有效的访问凭据"))
            response.status_code = 401
            response.headers["WWW-Authenticate"] = f'Basic realm="{settings.product_name}", charset="UTF-8"'
            return response
        if request.method in UNSAFE_METHODS and not _origin_allowed(settings):
            return jsonify(_error_payload(403, "origin_rejected", "拒绝跨站写操作")), 403
        return None

    @app.after_request
    def platform_after_request(response: Response) -> Response:
        duration = time.monotonic() - getattr(g, "request_started_monotonic", time.monotonic())
        metrics.finish(response.status_code, duration)
        response.headers["X-Request-ID"] = getattr(g, "request_id", "")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'self'; frame-ancestors 'none'; "
            "form-action 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
            "connect-src 'self'; style-src 'self'; script-src 'self'"
        )
        if settings.force_https_headers or request.is_secure:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if request.path.startswith("/api/") or request.path in PUBLIC_PATHS:
            response.headers.setdefault("Cache-Control", "no-store, max-age=0")
        response.headers.pop("Server", None)
        if settings.access_log:
            event = {
                "event": "http_request",
                "request_id": getattr(g, "request_id", None),
                "method": request.method,
                "path": request.path,
                "status": response.status_code,
                "duration_ms": round(duration * 1000, 3),
                "remote_addr": request.remote_addr,
            }
            message = json.dumps(event, ensure_ascii=False, separators=(",", ":")) if settings.json_logs else " ".join(f"{key}={value}" for key, value in event.items())
            app.logger.log(logging.WARNING if response.status_code >= 400 else logging.INFO, message)
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def payload_too_large(_: RequestEntityTooLarge) -> tuple[Response, int]:
        size_mb = round(settings.max_content_length / (1024 * 1024), 2)
        return jsonify(_error_payload(413, "payload_too_large", f"上传内容不能超过 {size_mb:g} MiB")), 413

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException) -> tuple[Response | str, int]:
        message = exc.description if isinstance(exc.description, str) else exc.name
        if request.path.startswith("/api/"):
            return jsonify(_error_payload(exc.code or 500, exc.name.lower().replace(" ", "_"), message)), exc.code or 500
        return render_template("error.html", status=exc.code or 500, title=exc.name, message=message, request_id=getattr(g, "request_id", None)), exc.code or 500

    @app.errorhandler(Exception)
    def unhandled_error(exc: Exception) -> tuple[Response | str, int]:
        app.logger.exception("unhandled_request_error request_id=%s", getattr(g, "request_id", None))
        message = "服务器处理请求时发生内部错误"
        if request.path.startswith("/api/"):
            return jsonify(_error_payload(500, "internal_error", message)), 500
        return render_template("error.html", status=500, title="内部错误", message=message, request_id=getattr(g, "request_id", None)), 500

    @app.get("/healthz")
    def healthz() -> Response:
        return jsonify({"ok": True, "service": settings.product_name})

    @app.get("/readyz")
    def readyz() -> tuple[Response, int] | Response:
        ready = not runtime.closed and bool(runtime.services)
        payload = {"ok": ready, "service_count": len(runtime.services), "state": "ready" if ready else "stopping"}
        return jsonify(payload) if ready else (jsonify(payload), 503)

    @app.get("/api/system/version")
    def system_version() -> Response:
        return jsonify({"ok": True, **settings.public(), "server_time": datetime.now(UTC).isoformat()})

    @app.get("/api/system/status")
    def system_status() -> Response:
        modules = _module_snapshot(runtime)
        return jsonify({
            "ok": all(module["ok"] for module in modules),
            "product": settings.public(),
            "metrics": metrics.snapshot(),
            "modules": modules,
            "server_time": datetime.now(UTC).isoformat(),
        })

    @app.get("/api/system/metrics")
    def system_metrics() -> Response:
        return jsonify({"ok": True, "metrics": metrics.snapshot()})

    return runtime
