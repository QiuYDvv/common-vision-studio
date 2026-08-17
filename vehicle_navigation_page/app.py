"""车辆视觉导航独立页面、后台消费者和 Flask API。"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, render_template, request

from camera_capture_page.app import CameraCaptureService
from session_core.events import ResultEvent, config_revision, event_bus
from video_source_page.core.compat import (
    acquire_video_source,
    freshness,
    latest_frame_packet,
    release_video_source,
    wait_for_frame,
)

from .core import NavigationConfig, VehicleNavigationPipeline

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_CALIBRATION_PATH = "camera_calibration_page/outputs/calibration_result.npz"


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _finite(value: Any, name: str, minimum: float, maximum: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 无效") from exc
    if not np.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        raise ValueError(f"{name} 无效")
    return number


def _source_points(value: Any, fallback: tuple[tuple[float, float], ...]) -> tuple[tuple[float, float], ...]:
    if value is None:
        return fallback
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("source_points_norm 必须是四个二维点")
    points: list[tuple[float, float]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("source_points_norm 必须是四个二维点")
        points.append((_finite(item[0], "source x", 0.0, 1.0), _finite(item[1], "source y", 0.0, 1.0)))
    return tuple(points)


@dataclass(slots=True)
class VehicleNavigationSettings:
    camera_calibration_path: str = DEFAULT_CALIBRATION_PATH
    require_calibration: bool = True
    require_metric_perspective: bool = True
    jpeg_quality: int = 82
    preview_fps: float = 12.0
    polarity: str = "dark"
    roi_top_ratio: float = 0.38
    confidence_threshold: float = 0.36
    lookahead_norm: float = 0.18
    perspective_enabled: bool = False
    source_points_norm: tuple[tuple[float, float], ...] = (
        (0.38, 0.48), (0.62, 0.48), (0.92, 0.98), (0.08, 0.98),
    )
    destination_margin_ratio: float = 0.18
    ground_width_m: float = 0.0
    ground_depth_m: float = 0.0
    event_confirm_frames: int = 3
    lost_after_frames: int = 5
    recovery_confirm_frames: int = 4
    search_timeout_seconds: float = 3.0
    target_enabled: bool = True
    target_detection_interval: int = 4
    marker_size_m: float = 0.05
    qr_size_m: float = 0.0
    horizontal_fov_deg: float = 62.0


class VehicleNavigationService:
    """只消费共享相机最新帧；第一阶段不向任何车辆执行器发送命令。"""

    CONSUMER_ID = "vehicle_navigation"
    MAX_RESULT_AGE_MS = 250.0

    def __init__(
        self,
        camera_service: CameraCaptureService,
        settings: VehicleNavigationSettings | None = None,
        *,
        pipeline: VehicleNavigationPipeline | None = None,
    ) -> None:
        self.camera_service = camera_service
        self.settings = settings or VehicleNavigationSettings()
        self._validate_settings(self.settings)
        self.pipeline = pipeline or self._new_pipeline()
        self.pipeline_lock = threading.RLock()
        self.state_lock = threading.RLock()
        self.frame_condition = threading.Condition()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.latest_jpeg: bytes | None = None
        self.latest_result: dict[str, Any] | None = None
        self.output_frame_id = 0
        self.last_input_frame_id = -1
        self.processed_frames = 0
        self.skipped_frames = 0
        self.last_error: str | None = None
        self.processing_timestamps: deque[float] = deque(maxlen=120)
        self.last_frame_shape: tuple[int, int] | None = None
        self._camera_started_by_navigation = False
        self._last_preview_timestamp = 0.0
        self.last_source_generation: int | None = None
        self.last_result_capture_monotonic: float | None = None
        self.last_source_freshness = freshness(None, self.MAX_RESULT_AGE_MS)

    @property
    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def _calibration_path(self) -> Path:
        path = Path(self.settings.camera_calibration_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @staticmethod
    def _validate_settings(settings: VehicleNavigationSettings) -> None:
        if not 1 <= int(settings.jpeg_quality) <= 100:
            raise ValueError("jpeg_quality 必须位于 [1, 100]")
        if not np.isfinite(float(settings.preview_fps)) or settings.preview_fps <= 0 or settings.preview_fps > 30:
            raise ValueError("preview_fps 必须位于 (0, 30]")
        if settings.polarity not in {"dark", "bright", "auto"}:
            raise ValueError("polarity 必须是 dark、bright 或 auto")
        if int(settings.event_confirm_frames) < 1:
            raise ValueError("event_confirm_frames 必须大于 0")

    @staticmethod
    def _config_from_settings(settings: VehicleNavigationSettings) -> NavigationConfig:
        config = NavigationConfig()
        config.line.polarity = settings.polarity
        config.line.roi_top_ratio = settings.roi_top_ratio
        config.line.confidence_threshold = settings.confidence_threshold
        config.line.lookahead_norm = settings.lookahead_norm
        config.perspective.enabled = settings.perspective_enabled
        config.perspective.source_points_norm = settings.source_points_norm
        config.perspective.destination_margin_ratio = settings.destination_margin_ratio
        config.perspective.ground_width_m = settings.ground_width_m
        config.perspective.ground_depth_m = settings.ground_depth_m
        config.events.confirm_frames = settings.event_confirm_frames
        config.recovery.lost_after_frames = settings.lost_after_frames
        config.recovery.recovery_confirm_frames = settings.recovery_confirm_frames
        config.recovery.search_timeout_seconds = settings.search_timeout_seconds
        config.target.enabled = settings.target_enabled
        config.target.detection_interval = settings.target_detection_interval
        config.target.marker_size_m = settings.marker_size_m
        config.target.qr_size_m = settings.qr_size_m
        config.target.horizontal_fov_deg = settings.horizontal_fov_deg
        config.validate()
        return config

    def _navigation_config(self) -> NavigationConfig:
        return self._config_from_settings(self.settings)

    def _new_pipeline(self) -> VehicleNavigationPipeline:
        return VehicleNavigationPipeline(
            self._navigation_config(),
            calibration_path=self._calibration_path(),
            require_calibration=self.settings.require_calibration,
            require_metric_perspective=self.settings.require_metric_perspective,
        )

    def _reset_runtime(self) -> None:
        with self.state_lock:
            self.latest_jpeg = None
            self.latest_result = None
            self.output_frame_id = 0
            self.last_input_frame_id = -1
            self.processed_frames = self.skipped_frames = 0
            self.last_error = None
            self.processing_timestamps.clear()
            self.last_frame_shape = None
            self._last_preview_timestamp = 0.0
        with self.pipeline_lock:
            self.pipeline.reset()

    def start(self) -> dict[str, Any]:
        if self.running:
            return self.status()
        self._reset_runtime()
        self.stop_event.clear()
        self._camera_started_by_navigation = acquire_video_source(self.camera_service, self.CONSUMER_ID)
        self.thread = threading.Thread(target=self._process_loop, name="vehicle-navigation", daemon=True)
        self.thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        with self.frame_condition:
            self.frame_condition.notify_all()
        if self.thread and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=3.0)
        self.thread = None
        release_video_source(
            self.camera_service, self.CONSUMER_ID, self._camera_started_by_navigation,
            release_legacy=False,
        )
        self._camera_started_by_navigation = False
        return self.status()

    def reset(self) -> dict[str, Any]:
        with self.pipeline_lock:
            self.pipeline.reset()
        with self.state_lock:
            self.latest_result = None
            self.last_error = None
        return self.status()

    def set_route(self, payload: dict[str, Any]) -> dict[str, Any]:
        values = payload.get("commands", payload.get("route", []))
        if isinstance(values, str):
            values = [item.strip() for item in values.split(",") if item.strip()]
        if not isinstance(values, (list, tuple)):
            raise ValueError("commands 必须是数组或逗号分隔字符串")
        with self.pipeline_lock:
            pending = self.pipeline.set_route([str(value) for value in values])
            route = self.pipeline.state_machine.route_status()
        return {"commands": pending, "route": route}

    def update_settings(self, data: dict[str, Any]) -> dict[str, Any]:
        current = self.settings
        points = _source_points(data.get("source_points_norm"), current.source_points_norm)
        polarity = str(data.get("polarity", current.polarity)).strip().lower()
        updated = VehicleNavigationSettings(
            camera_calibration_path=str(data.get("camera_calibration_path", current.camera_calibration_path)).strip(),
            require_calibration=_as_bool(data.get("require_calibration"), current.require_calibration),
            require_metric_perspective=_as_bool(data.get("require_metric_perspective"), current.require_metric_perspective),
            jpeg_quality=int(data.get("jpeg_quality", current.jpeg_quality)),
            preview_fps=_finite(data.get("preview_fps", current.preview_fps), "preview_fps", 0.1, 30.0),
            polarity=polarity,
            roi_top_ratio=_finite(data.get("roi_top_ratio", current.roi_top_ratio), "roi_top_ratio", 0.0, 0.9),
            confidence_threshold=_finite(data.get("confidence_threshold", current.confidence_threshold), "confidence_threshold", 0.0, 1.0),
            lookahead_norm=_finite(data.get("lookahead_norm", current.lookahead_norm), "lookahead_norm", 0.0, 1.0),
            perspective_enabled=_as_bool(data.get("perspective_enabled"), current.perspective_enabled),
            source_points_norm=points,
            destination_margin_ratio=_finite(data.get("destination_margin_ratio", current.destination_margin_ratio), "destination_margin_ratio", 0.0, 0.49),
            ground_width_m=_finite(data.get("ground_width_m", current.ground_width_m), "ground_width_m", 0.0),
            ground_depth_m=_finite(data.get("ground_depth_m", current.ground_depth_m), "ground_depth_m", 0.0),
            event_confirm_frames=int(_finite(data.get("event_confirm_frames", current.event_confirm_frames), "event_confirm_frames", 1)),
            lost_after_frames=int(_finite(data.get("lost_after_frames", current.lost_after_frames), "lost_after_frames", 1)),
            recovery_confirm_frames=int(_finite(data.get("recovery_confirm_frames", current.recovery_confirm_frames), "recovery_confirm_frames", 1)),
            search_timeout_seconds=_finite(data.get("search_timeout_seconds", current.search_timeout_seconds), "search_timeout_seconds", 0.1),
            target_enabled=_as_bool(data.get("target_enabled"), current.target_enabled),
            target_detection_interval=int(_finite(data.get("target_detection_interval", current.target_detection_interval), "target_detection_interval", 1)),
            marker_size_m=_finite(data.get("marker_size_m", current.marker_size_m), "marker_size_m", 0.001),
            qr_size_m=_finite(data.get("qr_size_m", current.qr_size_m), "qr_size_m", 0.0),
            horizontal_fov_deg=_finite(data.get("horizontal_fov_deg", current.horizontal_fov_deg), "horizontal_fov_deg", 1.0, 179.0),
        )
        self._validate_settings(updated)
        candidate = VehicleNavigationPipeline(
            self._config_from_settings(updated), calibration_path=self._path_for(updated.camera_calibration_path),
            require_calibration=updated.require_calibration,
            require_metric_perspective=updated.require_metric_perspective,
        )
        with self.pipeline_lock:
            previous = self.pipeline
            old_route = self.pipeline.state_machine.route_status().get("pending", [])
            candidate.set_route([str(value) for value in old_route])
            self.settings = updated
            self.pipeline = candidate
        previous.close()
        return asdict(self.settings)

    def _path_for(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @staticmethod
    def _error_frame(frame: np.ndarray, message: str) -> np.ndarray:
        output = frame.copy()
        cv2.rectangle(output, (0, 0), (output.shape[1], 52), (20, 20, 20), -1)
        cv2.putText(output, f"Navigation error: {message}"[:130], (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 170, 255), 2)
        return output

    def _publish_frame(self, frame: np.ndarray) -> bytes | None:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(self.settings.jpeg_quality)])
        if not ok:
            return None
        jpeg = encoded.tobytes()
        with self.frame_condition:
            self.latest_jpeg = jpeg
            self.output_frame_id += 1
            self.frame_condition.notify_all()
        return jpeg

    def _process_loop(self) -> None:
        last_seen = -1
        while not self.stop_event.is_set():
            packet = wait_for_frame(self.camera_service, last_seen, timeout=0.25)
            frame_freshness = freshness(packet, self.MAX_RESULT_AGE_MS)
            with self.state_lock:
                self.last_source_freshness = frame_freshness
            if packet is None:
                with self.state_lock:
                    self.last_error = self.camera_service.status().get("camera_error") or "等待摄像头画面"
                self.stop_event.wait(0.03)
                continue
            if frame_freshness["stale"]:
                with self.state_lock:
                    self.last_error = "视频帧已过期，导航控制已禁止"
                self.stop_event.wait(0.03)
                continue
            input_id, timestamp, frame = packet.frame_id, packet.received_monotonic, packet.image
            if self.last_source_generation != packet.source_generation:
                with self.pipeline_lock:
                    self.pipeline.reset()
                self.last_source_generation = packet.source_generation
                last_seen = -1
            if input_id == last_seen:
                continue
            if last_seen >= 0 and input_id > last_seen + 1:
                with self.state_lock:
                    self.skipped_frames += input_id - last_seen - 1
            last_seen = input_id
            started = time.monotonic()
            try:
                render_debug = self.latest_jpeg is None or timestamp - self._last_preview_timestamp >= 1.0 / self.settings.preview_fps
                with self.pipeline_lock:
                    output = self.pipeline.process(
                        frame, frame_id=input_id, timestamp=timestamp, render_debug=render_debug,
                    )
                payload = output.result.to_dict()
                payload.update({
                    "source_id": packet.source_id,
                    "source_generation": packet.source_generation,
                    "frame_age_ms": frame_freshness["frame_age_ms"],
                    "result_stale": False,
                })
                debug_frame = output.debug_frame
                error = None
            except Exception as exc:
                payload = None
                debug_frame = self._error_frame(frame, str(exc))
                error = str(exc)
            completed = time.monotonic()
            with self.state_lock:
                self.last_input_frame_id = input_id
                self.last_frame_shape = frame.shape[:2]
                self.processed_frames += 1
                self.processing_timestamps.append(completed)
                self.last_error = error
                self.latest_result = payload
                self.last_result_capture_monotonic = timestamp
            preview_jpeg = None
            if debug_frame is not None:
                self._last_preview_timestamp = timestamp
                preview_jpeg = self._publish_frame(debug_frame)
            if event_bus.has_subscribers("result"):
                event_payload = payload or {
                    "schema_version": 1,
                    "frame_id": input_id,
                    "line": {"detected": False, "confidence": 0.0},
                    "navigation": {"state": "fault", "command": "stop"},
                    "control_allowed": False,
                    "error": error,
                }
                event_bus.publish(
                    "result",
                    ResultEvent(
                        module="vehicle_navigation",
                        input_frame_id=input_id,
                        capture_monotonic_ns=int(timestamp * 1_000_000_000),
                        emitted_monotonic_ns=time.monotonic_ns(),
                        emitted_wall_time_ns=time.time_ns(),
                        config_revision=config_revision(asdict(self.settings)),
                        payload=event_payload,
                        processing_ms=(completed - started) * 1000.0,
                        preview_jpeg=preview_jpeg,
                    ),
                )
            if error:
                self.stop_event.wait(0.08)

    def frames(self) -> Iterator[bytes]:
        last_id = -1
        while not self.stop_event.is_set():
            with self.frame_condition:
                self.frame_condition.wait_for(lambda: self.output_frame_id != last_id or self.stop_event.is_set(), timeout=1.0)
                jpeg, current_id = self.latest_jpeg, self.output_frame_id
            if jpeg is None:
                continue
            last_id = current_id
            yield b"--frame\r\nContent-Type: image/jpeg\r\n" + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n"

    def _processing_fps(self) -> float:
        with self.state_lock:
            values = list(self.processing_timestamps)
        if len(values) < 2:
            return 0.0
        duration = values[-1] - values[0]
        return (len(values) - 1) / duration if duration > 0 else 0.0

    def latest_results(self) -> dict[str, Any]:
        with self.state_lock:
            value = self.latest_result
            capture_timestamp = self.last_result_capture_monotonic
            generation = self.last_source_generation
        current = freshness(latest_frame_packet(self.camera_service), self.MAX_RESULT_AGE_MS)
        result_age_ms = None if capture_timestamp is None else max(0.0, (time.monotonic() - capture_timestamp) * 1000.0)
        result_stale = bool(
            value is None or result_age_ms is None or result_age_ms > self.MAX_RESULT_AGE_MS
            or generation != current.get("source_generation")
        )
        if value is not None:
            result = dict(value)
            result["result_age_ms"] = None if result_age_ms is None else round(result_age_ms, 2)
            result["result_stale"] = result_stale
            if result_stale:
                result["control_allowed"] = False
                navigation = dict(result.get("navigation") or {})
                navigation.update({"command": "stop", "reason": "stale_video_source"})
                result["navigation"] = navigation
            return result
        return {
            "schema_version": 1, "frame_id": None, "timestamp": None, "processing_ms": 0.0,
            "line": {"detected": False, "confidence": 0.0},
            "events": {"intersection": "none", "available_directions": [], "stop_line": False},
            "navigation": {"state": "idle", "command": "hold", "reason": "not_started", "route_request": None},
            "recovery": {"lost_frames": 0, "recovery_frames": 0, "search_direction": None},
            "target": {"detected": False}, "calibration_valid": False,
            "perspective_valid": False, "control_allowed": False, "debug": {},
            "source_generation": generation, "result_age_ms": None, "result_stale": True,
        }

    def status(self) -> dict[str, Any]:
        with self.pipeline_lock:
            calibration = self.pipeline.calibration_status(self.last_frame_shape)
            health = self.pipeline.health()
            route = self.pipeline.state_machine.route_status()
        with self.state_lock:
            state = {
                "running": self.running,
                "processed_frames": self.processed_frames,
                "skipped_frames": self.skipped_frames,
                "last_input_frame_id": self.last_input_frame_id,
                "last_error": self.last_error,
                "camera_started_by_navigation": self._camera_started_by_navigation,
                "source_freshness": dict(self.last_source_freshness),
            }
        return state | {
            "output_only": True,
            "processing_fps": round(self._processing_fps(), 2),
            "camera": self.camera_service.status(),
            "settings": asdict(self.settings),
            "calibration": {"path": str(self._calibration_path()), **calibration},
            "route": route,
            "health": health,
            "results": self.latest_results(),
        }

    def close(self) -> None:
        self.stop()
        with self.pipeline_lock:
            self.pipeline.close()


def create_blueprint(service: VehicleNavigationService) -> Blueprint:
    page = Blueprint(
        "vehicle_navigation", __name__, url_prefix="/vehicle-navigation",
        template_folder="templates", static_folder="static",
    )

    def action(callback: Any, success: int = 200) -> Response:
        try:
            return jsonify(callback()), success
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    page.add_url_rule("/", "index", lambda: render_template("vehicle_navigation/index.html", base_url=page.url_prefix))
    page.add_url_rule("/video_feed", "video_feed", lambda: Response(service.frames(), mimetype="multipart/x-mixed-replace; boundary=frame"))
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule("/api/health", "health", lambda: jsonify({"ok": True, "running": service.running, "output_only": True}))
    page.add_url_rule("/api/results/latest", "results", lambda: jsonify(service.latest_results()))
    page.add_url_rule("/api/start", "start", lambda: action(service.start), methods=["POST"])
    page.add_url_rule("/api/stop", "stop", lambda: action(service.stop), methods=["POST"])
    page.add_url_rule("/api/reset", "reset", lambda: action(service.reset), methods=["POST"])
    page.add_url_rule(
        "/api/settings", "settings",
        lambda: action(lambda: {"settings": service.update_settings(request.get_json(silent=True) or {})}),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/route", "route",
        lambda: action(lambda: service.set_route(request.get_json(silent=True) or {})),
        methods=["POST"],
    )
    return page
