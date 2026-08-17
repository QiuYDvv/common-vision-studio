"""通用目标识别页面服务和 Flask API。"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, render_template, request

from camera_capture_page.app import CameraCaptureService
from recognition_core import RecognitionBatch, RecognitionContext, RecognitionEngine, TargetObservation
from recognition_core.geometry import CameraCalibration
from recognition_core.recognizers import (
    CharacterRecognizer,
    ColorRecognizer,
    FiducialRecognizer,
    ModelRegistry,
    QRRecognizer,
    ShapeRecognizer,
    TemplateRecognizer,
    YoloRecognizer,
)
from session_core.events import ResultEvent, config_revision, event_bus
from video_source_page.core.compat import (
    acquire_video_source,
    freshness,
    latest_frame_packet,
    release_video_source,
    wait_for_frame,
)

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_INTERVALS = {
    "color": 1,
    "shape": 1,
    "character": 3,
    "qr": 3,
    "fiducial": 2,
    "template": 3,
    "yolo": 2,
}


@dataclass(slots=True)
class RecognitionSettings:
    camera_calibration_path: str = "camera_calibration_page/outputs/calibration_result.npz"
    jpeg_quality: int = 82
    enabled_recognizers: tuple[str, ...] = ("color", "shape", "character", "qr", "fiducial", "template", "yolo")
    intervals: dict[str, int] = field(default_factory=lambda: DEFAULT_INTERVALS.copy())


def _recognizer_color(name: str) -> tuple[int, int, int]:
    return {
        "color": (80, 210, 255), "shape": (80, 230, 130), "character": (255, 190, 70),
        "qr": (220, 110, 255), "fiducial": (255, 130, 70), "template": (90, 180, 255),
        "yolo": (70, 90, 255),
    }.get(name, (220, 220, 220))


class TargetRecognitionService:
    CONSUMER_ID = "target_recognition"
    MAX_RESULT_AGE_MS = 1000.0

    def __init__(
        self,
        camera_service: CameraCaptureService,
        settings: RecognitionSettings | None = None,
        *,
        engine: RecognitionEngine | None = None,
        template_root: str | Path | None = None,
        model_roots: list[str | Path] | None = None,
    ) -> None:
        self.camera_service = camera_service
        self.settings = settings or RecognitionSettings()
        if not 1 <= int(self.settings.jpeg_quality) <= 100:
            raise ValueError("JPEG 质量必须位于 [1, 100]")

        self.template_recognizer: TemplateRecognizer | None = None
        self.yolo_recognizer: YoloRecognizer | None = None
        self.model_registry: ModelRegistry | None = None
        self.engine = engine or self._build_engine(template_root, model_roots)

        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.frame_condition = threading.Condition()
        self.state_lock = threading.RLock()
        self.latest_jpeg: bytes | None = None
        self.latest_batch: RecognitionBatch | None = None
        self.output_frame_id = 0
        self.last_input_frame_id = -1
        self.processed_frames = 0
        self.skipped_frames = 0
        self.last_error: str | None = None
        self.processing_timestamps: deque[float] = deque(maxlen=120)
        self._wall_clock_offset = time.time() - time.monotonic()
        self._camera_started_by_recognition = False
        self.last_source_generation: int | None = None
        self.last_result_capture_monotonic: float | None = None
        self.last_source_freshness = freshness(None, self.MAX_RESULT_AGE_MS)
        self._model_switching: str | None = None
        self._model_switch_error: str | None = None
        self.calibration: CameraCalibration | None = None
        self.calibration_error: str | None = None
        self._load_calibration()

    def _build_engine(
        self,
        template_root: str | Path | None,
        model_roots: list[str | Path] | None,
    ) -> RecognitionEngine:
        engine = RecognitionEngine()
        self.template_recognizer = TemplateRecognizer(template_root or ROOT / "reference_templates")
        self.model_registry = ModelRegistry(model_roots or [ROOT / "models", PROJECT_ROOT / "ball_tracking_page" / "models"])
        self.yolo_recognizer = YoloRecognizer(self.model_registry)
        recognizers = (
            ColorRecognizer(), ShapeRecognizer(), CharacterRecognizer(), QRRecognizer(),
            FiducialRecognizer(), self.template_recognizer, self.yolo_recognizer,
        )
        enabled = set(self.settings.enabled_recognizers)
        for recognizer in recognizers:
            engine.register(
                recognizer,
                enabled=recognizer.name in enabled,
                interval=int(self.settings.intervals.get(recognizer.name, 1)),
            )
        return engine

    @property
    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def _calibration_path(self) -> Path:
        path = Path(self.settings.camera_calibration_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def _load_calibration(self) -> None:
        try:
            self.calibration = CameraCalibration.load(self._calibration_path())
            self.calibration_error = None
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.calibration = None
            self.calibration_error = str(exc)

    def start(self) -> dict[str, Any]:
        if self.running:
            return self.status()
        self.stop_event.clear()
        self.last_error = None
        self._camera_started_by_recognition = acquire_video_source(self.camera_service, self.CONSUMER_ID)
        self.thread = threading.Thread(target=self._process_loop, name="target-recognition", daemon=True)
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
            self.camera_service, self.CONSUMER_ID, self._camera_started_by_recognition,
            release_legacy=False,
        )
        self._camera_started_by_recognition = False
        return self.status()

    def configure(self, payload: dict[str, Any]) -> dict[str, Any]:
        recognizers = payload.get("recognizers", payload)
        if not isinstance(recognizers, dict):
            raise ValueError("recognizers 必须是对象")
        normalized: dict[str, dict[str, Any]] = {}
        for name, values in recognizers.items():
            if not isinstance(values, dict):
                raise ValueError(f"{name} 的配置必须是对象")
            normalized[str(name)] = values
        self.engine.configure(normalized)
        current = self.engine.status()
        self.settings.enabled_recognizers = tuple(
            name for name, state in current.items() if state.get("enabled")
        )
        self.settings.intervals = {
            name: int(state.get("interval", 1)) for name, state in current.items()
        }
        return self.status()

    def reload_resources(self) -> dict[str, Any]:
        self._load_calibration()
        templates = None if self.template_recognizer is None else self.template_recognizer.reload()
        models = None if self.model_registry is None else self.model_registry.reload()
        return {"calibration": self._calibration_status(), "templates": templates, "models": models}

    def activate_model(self, model_id: str) -> dict[str, Any]:
        if self.yolo_recognizer is None:
            raise RuntimeError("YOLO 识别器不可用")
        model_id = str(model_id).strip()
        if not model_id:
            raise ValueError("模型 ID 不能为空")
        with self.state_lock:
            if self._model_switching is not None:
                raise RuntimeError(f"正在加载模型 {self._model_switching}")
            self._model_switching = model_id
            self._model_switch_error = None
        shape = (360, 640)
        snapshot = self.camera_service.latest_frame_snapshot()
        if snapshot is not None:
            shape = snapshot[2].shape[:2]

        def worker() -> None:
            try:
                assert self.yolo_recognizer is not None
                self.yolo_recognizer.activate(model_id, warmup_shape=(int(shape[0]), int(shape[1])))
                error = None
            except Exception as exc:
                error = str(exc)
            with self.state_lock:
                self._model_switch_error = error
                self._model_switching = None

        threading.Thread(target=worker, name="yolo-model-switch", daemon=True).start()
        return self.model_status()

    def model_status(self) -> dict[str, Any]:
        with self.state_lock:
            switching, switch_error = self._model_switching, self._model_switch_error
        registry = {"models": [], "errors": []} if self.model_registry is None else self.model_registry.to_dict()
        yolo = {"ok": False, "active_model": None} if self.yolo_recognizer is None else self.yolo_recognizer.health()
        return {"registry": registry, "yolo": yolo, "switching": switching, "switch_error": switch_error}

    def _context(self, frame_id: int, monotonic_timestamp: float, frame: np.ndarray) -> RecognitionContext:
        calibration = self.calibration
        calibrated = calibration is not None and calibration.matches(frame)
        return RecognitionContext(
            frame_id=frame_id,
            timestamp=monotonic_timestamp + self._wall_clock_offset,
            monotonic_timestamp=monotonic_timestamp,
            camera_matrix=None if not calibrated else calibration.camera_matrix,
            dist_coeffs=None if not calibrated else calibration.dist_coeffs,
        )

    @staticmethod
    def _draw_polygon(frame: np.ndarray, target: TargetObservation, color: tuple[int, int, int]) -> None:
        points = target.attributes.get("corners") or target.attributes.get("polygon")
        if not isinstance(points, list) or len(points) < 3:
            return
        values = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        cv2.polylines(frame, [values.astype(np.int32)], True, color, 2, cv2.LINE_AA)

    def _annotate(self, frame: np.ndarray, batch: RecognitionBatch) -> np.ndarray:
        output = frame.copy()
        for target in batch.targets:
            color = _recognizer_color(target.recognizer)
            box = target.bbox
            first = (round(box.x_min), round(box.y_min))
            second = (round(box.x_max), round(box.y_max))
            cv2.rectangle(output, first, second, color, 2, cv2.LINE_AA)
            self._draw_polygon(output, target, color)
            center = (round(target.center.x), round(target.center.y))
            cv2.drawMarker(output, center, color, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
            label = f"{target.category} {target.confidence:.2f}"
            if target.distance_m is not None:
                label += f" {target.distance_m:.2f}m"
            marker_id = target.attributes.get("marker_id")
            if marker_id is not None:
                label += f" id={marker_id}"
            cv2.putText(output, label[:72], (first[0], max(18, first[1] - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)
            if target.pose is not None and self.calibration is not None and self.calibration.matches(frame):
                try:
                    axis_length = float(target.attributes.get("physical_size_m") or 0.05) * 0.6
                    cv2.drawFrameAxes(
                        output, self.calibration.camera_matrix, self.calibration.dist_coeffs,
                        np.asarray(target.pose.rotation_rvec, np.float64),
                        np.asarray(target.pose.translation_m, np.float64),
                        max(axis_length, 0.01), 2,
                    )
                except cv2.error:
                    pass
        cv2.putText(
            output,
            f"targets={len(batch.targets)} processing={batch.processing_ms:.1f}ms",
            (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (90, 230, 150), 2, cv2.LINE_AA,
        )
        return output

    def _publish(self, frame: np.ndarray, batch: RecognitionBatch) -> bytes | None:
        annotated = self._annotate(frame, batch)
        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, int(self.settings.jpeg_quality)])
        if not ok:
            return None
        jpeg = encoded.tobytes()
        with self.state_lock:
            self.latest_batch = batch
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
                    self.last_error = "视频帧已过期，暂停识别"
                self.stop_event.wait(0.03)
                continue
            frame_id, monotonic_timestamp, frame = packet.frame_id, packet.received_monotonic, packet.image
            if self.last_source_generation != packet.source_generation:
                self.engine.reset_tracking()
                with self.state_lock:
                    self.latest_batch = None
                self.last_source_generation = packet.source_generation
                last_seen = -1
            if frame_id == last_seen:
                continue
            if last_seen >= 0 and frame_id > last_seen + 1:
                with self.state_lock:
                    self.skipped_frames += frame_id - last_seen - 1
            last_seen = frame_id
            started = time.monotonic()
            batch = None
            preview_jpeg = None
            try:
                batch = self.engine.process(frame, self._context(frame_id, monotonic_timestamp, frame))
                preview_jpeg = self._publish(frame, batch)
                error = None
            except Exception as exc:
                error = str(exc)
            completed = time.monotonic()
            with self.state_lock:
                self.last_input_frame_id = frame_id
                self.processed_frames += 1
                self.processing_timestamps.append(completed)
                self.last_error = error
                self.last_result_capture_monotonic = monotonic_timestamp
            if event_bus.has_subscribers("result"):
                payload = (
                    batch.to_dict()
                    if batch is not None
                    else {
                        "schema_version": 1,
                        "frame_id": frame_id,
                        "target_count": 0,
                        "targets": [],
                        "error": error,
                    }
                )
                payload.update({
                    "source_id": packet.source_id,
                    "source_generation": packet.source_generation,
                    "frame_age_ms": frame_freshness["frame_age_ms"],
                    "result_stale": False,
                })
                event_bus.publish(
                    "result",
                    ResultEvent(
                        module="target_recognition",
                        input_frame_id=frame_id,
                        capture_monotonic_ns=int(monotonic_timestamp * 1_000_000_000),
                        emitted_monotonic_ns=time.monotonic_ns(),
                        emitted_wall_time_ns=time.time_ns(),
                        config_revision=config_revision(asdict(self.settings)),
                        payload=payload,
                        processing_ms=(completed - started) * 1000.0,
                        preview_jpeg=preview_jpeg,
                    ),
                )
            if error:
                time.sleep(0.05)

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

    def _calibration_status(self) -> dict[str, Any]:
        calibration = self.calibration
        return {
            "path": str(self._calibration_path()),
            "available": calibration is not None,
            "image_size": None if calibration is None else list(calibration.image_size),
            "error": self.calibration_error,
        }

    def latest_results(self) -> dict[str, Any]:
        with self.state_lock:
            batch = self.latest_batch
            capture_timestamp = self.last_result_capture_monotonic
            generation = self.last_source_generation
        current = freshness(latest_frame_packet(self.camera_service), self.MAX_RESULT_AGE_MS)
        result_age_ms = None if capture_timestamp is None else max(0.0, (time.monotonic() - capture_timestamp) * 1000.0)
        result_stale = bool(
            batch is None or result_age_ms is None or result_age_ms > self.MAX_RESULT_AGE_MS
            or generation != current.get("source_generation")
        )
        empty = {
            "schema_version": 1,
            "frame_id": None,
            "timestamp": None,
            "processing_ms": 0.0,
            "target_count": 0,
            "targets": [],
        }
        value = empty if batch is None else batch.to_dict()
        return value | {
            "source_generation": generation,
            "result_age_ms": None if result_age_ms is None else round(result_age_ms, 2),
            "result_stale": result_stale,
        }

    def status(self) -> dict[str, Any]:
        with self.state_lock:
            state = {
                "running": self.running,
                "processed_frames": self.processed_frames,
                "skipped_frames": self.skipped_frames,
                "last_input_frame_id": self.last_input_frame_id,
                "last_error": self.last_error,
                "camera_started_by_recognition": self._camera_started_by_recognition,
                "source_freshness": dict(self.last_source_freshness),
            }
        return state | {
            "processing_fps": round(self._processing_fps(), 2),
            "camera": self.camera_service.status(),
            "calibration": self._calibration_status(),
            "recognizers": self.engine.status(),
            "models": self.model_status(),
            "results": self.latest_results(),
        }

    def close(self) -> None:
        self.stop()
        self.engine.close()


def create_blueprint(service: TargetRecognitionService) -> Blueprint:
    page = Blueprint(
        "target_recognition", __name__, url_prefix="/target-recognition",
        template_folder="templates", static_folder="static",
    )

    def action(callback: Any, success: int = 200) -> Response:
        try:
            return jsonify(callback()), success
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    page.add_url_rule("/", "index", lambda: render_template("target_recognition/index.html", base_url=page.url_prefix))
    page.add_url_rule("/video_feed", "video_feed", lambda: Response(service.frames(), mimetype="multipart/x-mixed-replace; boundary=frame"))
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule("/api/health", "health", lambda: jsonify({"ok": True, "running": service.running}))
    page.add_url_rule("/api/capabilities", "capabilities", lambda: jsonify(service.engine.capabilities()))
    page.add_url_rule("/api/results/latest", "results", lambda: jsonify(service.latest_results()))
    page.add_url_rule("/api/start", "start", lambda: action(service.start), methods=["POST"])
    page.add_url_rule("/api/stop", "stop", lambda: action(service.stop), methods=["POST"])
    page.add_url_rule("/api/settings", "settings", lambda: action(lambda: service.configure(request.get_json(silent=True) or {})), methods=["POST"])
    page.add_url_rule("/api/resources/reload", "reload_resources", lambda: action(service.reload_resources), methods=["POST"])
    page.add_url_rule("/api/models", "models", lambda: jsonify(service.model_status()))
    page.add_url_rule(
        "/api/models/activate", "activate_model",
        lambda: action(lambda: service.activate_model((request.get_json(silent=True) or {}).get("model_id", "")), 202),
        methods=["POST"],
    )
    return page
