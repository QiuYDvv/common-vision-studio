"""浏览器钢球检测与光流追踪页面。"""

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
    release_video_source,
    wait_for_frame,
)

from .core import AdaptiveBallDetector, AdaptiveBallDetectorConfig, AdaptiveFrameDetection, detector_config_for_mode
from .core.circle_refine_native import native_circle_available
from .core.ncnn_backend import native_ncnn_available
from .core.visualization import draw_detections

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = Path("models") / "balls_ncnn_model"
TRACKING_MODES = ("performance", "balanced", "precision")


@dataclass
class TrackingSettings:
    model_path: str = str(DEFAULT_MODEL_PATH)
    image_size: int = 512
    confidence: float = 0.35
    iou_threshold: float = 0.70
    mode: str = "balanced"
    detection_interval: int = 2
    track_scale: float = 0.5
    ncnn_backend: str = "ultralytics"
    ncnn_threads: int = 2
    circle_backend: str = "python"


def _finite_number(value: Any, name: str, minimum: float, maximum: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 无效") from exc
    if not np.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        raise ValueError(f"{name} 无效")
    return number


class BallTrackingService:
    """Consume the shared camera's newest frame and publish annotated results."""

    CONSUMER_ID = "ball_tracking"
    # A result older than the end-to-end control budget must never be exposed
    # as control-valid.  The frame remains available for diagnostics only.
    MAX_RESULT_AGE_MS = 80.0

    def __init__(
        self,
        camera_service: CameraCaptureService,
        settings: TrackingSettings | None = None,
    ) -> None:
        self.camera_service = camera_service
        self.settings = settings or TrackingSettings()
        self._detector_config()

        self.detector: AdaptiveBallDetector | None = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.frame_condition = threading.Condition()
        self.state_lock = threading.RLock()
        self.latest_jpeg: bytes | None = None
        self.output_frame_id = 0
        self.last_input_frame_id = -1
        self.last_result: AdaptiveFrameDetection | None = None
        self.last_error: str | None = None
        self.last_frame_shape: tuple[int, int] | None = None
        self.processed_frames = 0
        self.skipped_frames = 0
        self.correction_requests = 0
        self.processing_times: deque[float] = deque(maxlen=120)
        self.smoothed_fps = 0.0
        self._camera_started_by_tracker = False
        self.last_source_generation: int | None = None
        self.last_result_capture_monotonic: float | None = None
        self.last_source_freshness = freshness(None, self.MAX_RESULT_AGE_MS)

    @property
    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def _model_path(self, settings: TrackingSettings | None = None) -> Path:
        path = Path((settings or self.settings).model_path)
        return path if path.is_absolute() else ROOT / path

    def _detector_config(self, settings: TrackingSettings | None = None) -> AdaptiveBallDetectorConfig:
        settings = settings or self.settings
        if settings.mode not in TRACKING_MODES:
            raise ValueError("mode 必须是 performance、balanced 或 precision")
        if settings.ncnn_backend not in ("ultralytics", "cpp"):
            raise ValueError("ncnn_backend 必须是 ultralytics 或 cpp")
        if settings.circle_backend not in ("python", "cpp"):
            raise ValueError("circle_backend 必须是 python 或 cpp")
        if int(settings.ncnn_threads) <= 0:
            raise ValueError("ncnn_threads 必须大于 0")
        if int(settings.image_size) <= 0:
            raise ValueError("image_size 必须大于 0")
        for name in ("confidence", "iou_threshold"):
            _finite_number(getattr(settings, name), name, 0.0, 1.0)
        if int(settings.detection_interval) <= 0:
            raise ValueError("detection_interval 必须大于 0")
        track_scale = _finite_number(settings.track_scale, "track_scale", 0.01, 1.0)
        if track_scale > 1:
            raise ValueError("track_scale 必须在 (0, 1] 内")
        if not str(settings.model_path).strip():
            raise ValueError("model_path 不能为空")
        return detector_config_for_mode(
            settings.mode,  # type: ignore[arg-type]
            model_path=self._model_path(settings), image_size=int(settings.image_size), confidence=float(settings.confidence),
            iou_threshold=float(settings.iou_threshold), detection_interval=int(settings.detection_interval), track_scale=float(settings.track_scale),
            ncnn_backend=settings.ncnn_backend, ncnn_threads=int(settings.ncnn_threads),
            circle_backend=settings.circle_backend,
        )

    def _new_detector(self) -> AdaptiveBallDetector:
        return AdaptiveBallDetector(self._detector_config())

    def _reset_runtime(self) -> None:
        with self.state_lock:
            self.latest_jpeg = None
            self.output_frame_id = 0
            self.last_input_frame_id = -1
            self.last_result = None
            self.last_error = None
            self.last_frame_shape = None
            self.processed_frames = self.skipped_frames = self.correction_requests = 0
            self.processing_times.clear()
            self.smoothed_fps = 0.0

    @staticmethod
    def _result_payload(result: AdaptiveFrameDetection | None) -> dict[str, Any] | None:
        if result is None:
            return None
        payload = asdict(result)
        payload["count"] = result.count
        for name, digits in (("inference_ms", 3), ("tracking_ms", 3),
                             ("refinement_ms", 3), ("tracking_quality", 4)):
            payload[name] = round(float(payload[name]), digits)
        payload["timings"] = {
            name: round(float(value), 3)
            for name, value in asdict(result.timings).items()
        }
        payload["balls"] = []
        for ball in result.balls:
            item = asdict(ball)
            item["box_xyxy"] = [round(float(value), 2) for value in ball.box_xyxy]
            item["center_px"] = [round(float(value), 2) for value in ball.center_px]
            item["confidence"] = round(float(ball.confidence), 4)
            item["radius_px"] = round(float(ball.radius_px), 2)
            item["diameter_px"] = round(float(ball.diameter_px), 2)
            payload["balls"].append(item)
        return payload

    def _processing_fps(self) -> float:
        if len(self.processing_times) < 2:
            return 0.0
        duration = self.processing_times[-1] - self.processing_times[0]
        return (len(self.processing_times) - 1) / duration if duration > 0 else 0.0

    @staticmethod
    def _error_frame(frame: np.ndarray, message: str) -> np.ndarray:
        output = frame.copy()
        cv2.rectangle(output, (0, 0), (min(output.shape[1], 1200), 48), (20, 20, 20), -1)
        cv2.putText(output, message[:140], (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 180, 255), 2, cv2.LINE_AA)
        return output

    def _publish(self, frame: np.ndarray) -> bytes | None:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return None
        jpeg = encoded.tobytes()
        with self.frame_condition:
            self.latest_jpeg = jpeg
            self.output_frame_id += 1
            self.frame_condition.notify_all()
        return jpeg

    def _capture_status(self) -> dict[str, Any]:
        state = self.camera_service.status()
        return {name: state.get(name, False if name in ("running", "frame_ready") else None)
                for name in ("running", "frame_ready", "camera_error", "active_backend")}

    def start(self) -> dict[str, Any]:
        if self.running:
            return self.status()
        model_path = self._model_path()
        if not model_path.exists():
            raise RuntimeError(f"钢球追踪模型不存在：{model_path}")
        self._reset_runtime()
        self.detector = self._new_detector()
        self.stop_event.clear()
        self._camera_started_by_tracker = acquire_video_source(self.camera_service, self.CONSUMER_ID)
        self.thread = threading.Thread(target=self._process_loop, name="ball-tracking", daemon=True)
        self.thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        with self.frame_condition:
            self.frame_condition.notify_all()
        if self.thread and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=3)
        self.thread = None
        self.detector = None
        release_video_source(self.camera_service, self.CONSUMER_ID, self._camera_started_by_tracker)
        self._camera_started_by_tracker = False
        return self.status()

    def update_settings(self, data: dict[str, Any]) -> dict[str, Any]:
        values = asdict(self.settings)
        values["model_path"] = str(data.get("model_path", values["model_path"])).strip()
        values["mode"] = str(data.get("mode", values["mode"])).lower()
        for name in ("image_size", "detection_interval"):
            values[name] = int(data.get(name, values[name]))
        values["ncnn_backend"] = str(data.get("ncnn_backend", values["ncnn_backend"])).lower()
        values["ncnn_threads"] = int(data.get("ncnn_threads", values["ncnn_threads"]))
        values["circle_backend"] = str(data.get("circle_backend", values["circle_backend"])).lower()
        for name in ("confidence", "iou_threshold", "track_scale"):
            values[name] = _finite_number(data.get(name, values[name]), name, 0.01 if name == "track_scale" else 0.0, 1.0)
        updated = TrackingSettings(**values)
        self._detector_config(updated)
        was_running = self.running
        self.settings = updated
        if was_running:
            self.detector = self._new_detector()
            with self.state_lock:
                self.last_result = None
                self.last_error = None
                self.last_frame_shape = None
        return asdict(self.settings)

    def _process_loop(self) -> None:
        last_seen = -1
        while not self.stop_event.is_set():
            packet = wait_for_frame(self.camera_service, last_seen, timeout=0.25)
            frame_freshness = freshness(packet, self.MAX_RESULT_AGE_MS)
            with self.state_lock:
                self.last_source_freshness = frame_freshness
            if packet is None:
                with self.state_lock:
                    self.last_error = self._capture_status().get("camera_error") or "等待摄像头画面"
                self.stop_event.wait(0.03)
                continue

            if frame_freshness["stale"]:
                with self.state_lock:
                    self.last_result = None
                    self.last_error = "视频帧已过期，追踪结果已失效"
                self.stop_event.wait(0.03)
                continue
            input_id, timestamp, frame = packet.frame_id, packet.received_monotonic, packet.image
            if self.last_source_generation != packet.source_generation:
                self.detector = self._new_detector()
                self.last_frame_shape = None
                self.last_source_generation = packet.source_generation
                last_seen = -1
            if input_id == last_seen:
                continue
            if last_seen >= 0 and input_id > last_seen + 1:
                with self.state_lock:
                    self.skipped_frames += input_id - last_seen - 1
            last_seen = input_id

            shape = frame.shape[:2]
            if self.detector is None or self.last_frame_shape != shape:
                self.detector = self._new_detector()
                self.last_frame_shape = shape

            started = time.perf_counter()
            try:
                result = self.detector.detect(frame, timestamp=timestamp)
                annotated = draw_detections(frame, result, fps=self.smoothed_fps)
                error = None
            except Exception as exc:  # Model loading and inference errors are page state.
                result = None
                error = str(exc)
                annotated = self._error_frame(frame, f"Tracking error: {error}")

            completed = time.perf_counter()
            with self.state_lock:
                self.last_input_frame_id = input_id
                self.processed_frames += 1
                self.processing_times.append(completed)
                instant = 1.0 / max(completed - started, 1e-9)
                self.smoothed_fps = instant if not self.smoothed_fps else 0.9 * self.smoothed_fps + 0.1 * instant
                self.last_result = result
                self.last_error = error
                self.last_result_capture_monotonic = timestamp
                if result is not None:
                    self.correction_requests += int(result.correction_requested)
            preview_jpeg = self._publish(annotated)
            if event_bus.has_subscribers("result"):
                event_payload = self._result_payload(result) or {"count": 0, "balls": []}
                emitted_age_ms = max(0.0, (completed - timestamp) * 1000.0)
                emitted_stale = emitted_age_ms > self.MAX_RESULT_AGE_MS
                event_payload.update({
                    "source_id": packet.source_id,
                    "source_generation": packet.source_generation,
                    "frame_age_ms": frame_freshness["frame_age_ms"],
                    "result_age_ms": round(emitted_age_ms, 3),
                    "result_stale": emitted_stale,
                    "tracking_valid": bool(event_payload.get("tracking_valid")) and not emitted_stale,
                    "control_valid": bool(event_payload.get("tracking_valid")) and not emitted_stale,
                })
                if error is not None:
                    event_payload = {**event_payload, "error": error}
                event_bus.publish(
                    "result",
                    ResultEvent(
                        module="ball_tracking",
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
                # Avoid repeatedly loading a missing model at camera frame rate.
                time.sleep(0.1)

    def frames(self) -> Iterator[bytes]:
        last_id = -1
        while not self.stop_event.is_set():
            with self.frame_condition:
                self.frame_condition.wait_for(
                    lambda: self.output_frame_id != last_id or self.stop_event.is_set(), timeout=1
                )
                jpeg, current_id = self.latest_jpeg, self.output_frame_id
            if jpeg is None:
                continue
            last_id = current_id
            yield b"--frame\r\nContent-Type: image/jpeg\r\n" + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n"

    def status(self) -> dict[str, Any]:
        with self.state_lock:
            result = self._result_payload(self.last_result)
            processing_fps = self._processing_fps()
            capture_timestamp = self.last_result_capture_monotonic
            generation = self.last_source_generation
            source_freshness = dict(self.last_source_freshness)
            result_age_ms = None if capture_timestamp is None else max(0.0, (time.monotonic() - capture_timestamp) * 1000.0)
            result_stale = bool(
                result is None or result_age_ms is None or result_age_ms > self.MAX_RESULT_AGE_MS
                or generation != source_freshness.get("source_generation")
            )
            return {
                "running": self.running,
                "camera": self._capture_status(),
                "settings": asdict(self.settings),
                "model_path": str(self._model_path()),
                "model_exists": self._model_path().exists(),
                "native_backends": {
                    "ncnn_available": native_ncnn_available(),
                    "circle_available": native_circle_available(),
                },
                "processed_frames": self.processed_frames,
                "skipped_frames": self.skipped_frames,
                "last_input_frame_id": self.last_input_frame_id,
                "processing_fps": round(processing_fps, 2),
                "correction_requests": self.correction_requests,
                "last_error": self.last_error,
                "result": None if result is None else result | {
                    "source_generation": generation,
                    "result_age_ms": round(result_age_ms, 2),
                    "result_stale": result_stale,
                    "tracking_valid": bool(result.get("tracking_valid")) and not result_stale,
                    "control_valid": bool(result.get("tracking_valid")) and not result_stale,
                },
                "source_freshness": source_freshness,
                "result_stale": result_stale,
            }


def create_blueprint(service: BallTrackingService) -> Blueprint:
    page = Blueprint(
        "ball_tracking",
        __name__,
        url_prefix="/ball-tracking",
        template_folder="templates",
        static_folder="static",
    )

    def action(callback: Any, success: int = 200, error: int = 400) -> Response:
        try:
            return jsonify(callback()), success
        except (RuntimeError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), error

    page.add_url_rule("/", "index", lambda: render_template("ball_tracking/index.html", base_url=page.url_prefix))
    page.add_url_rule("/video_feed", "video_feed", lambda: Response(service.frames(), mimetype="multipart/x-mixed-replace; boundary=frame"))
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule("/api/health", "health", lambda: jsonify({"ok": True, "running": service.running}))
    page.add_url_rule("/api/start", "start", lambda: action(service.start, error=409), methods=["POST"])
    page.add_url_rule("/api/stop", "stop", lambda: action(service.stop), methods=["POST"])
    page.add_url_rule("/api/settings", "settings", lambda: action(
        lambda: {"settings": service.update_settings(request.get_json(silent=True) or {})}), methods=["POST"]
    )
    return page
