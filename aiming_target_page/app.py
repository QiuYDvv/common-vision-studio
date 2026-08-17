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
from flask import Blueprint, Flask, Response, jsonify, render_template, request

from camera_capture_page.app import CameraCaptureService
from gimbal_control_page.app import GimbalControlService
from session_core.events import ResultEvent, config_revision, event_bus
from video_source_page.core.compat import (
    acquire_video_source,
    freshness,
    release_video_source,
    wait_for_frame,
)

from .core import AimingVisionConfig, AimingVisionPipeline, CameraCalibrationModel, LaserReferenceModel

ROOT = Path(__file__).resolve().parent
DEFAULT_CALIBRATION_PATH = "camera_calibration_page/outputs/calibration_result.npz"
DEFAULT_LASER_REFERENCE_PATH = "aiming_target_page/config/laser_reference.json"


@dataclass
class AimingSettings:
    mode: str = "center"
    camera_calibration_path: str = DEFAULT_CALIBRATION_PATH
    laser_reference_path: str = DEFAULT_LASER_REFERENCE_PATH
    require_calibration: bool = True
    laser_detection_enabled: bool = False
    allow_reference_fallback: bool = False
    require_fresh_target: bool = True
    board_width_mm: float = 210.0
    board_height_mm: float = 297.0
    ring_radii_mm: tuple[float, ...] = (20.0, 40.0, 60.0, 80.0, 100.0)
    seconds_per_ring: float = 8.0
    dwell_seconds: float = 0.5
    ring_loop: bool = False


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


class AimingTargetService:
    """Consume the shared camera's newest frame and publish aiming diagnostics."""

    CONSUMER_ID = "aiming_target"
    MAX_RESULT_AGE_MS = 200.0

    def __init__(
        self,
        camera_service: CameraCaptureService,
        settings: AimingSettings | None = None,
        gimbal_service: GimbalControlService | None = None,
    ) -> None:
        self.camera_service = camera_service
        self.settings = settings or AimingSettings()
        self.gimbal_service = gimbal_service
        self.pipeline: AimingVisionPipeline | None = None
        self.calibration: CameraCalibrationModel | None = None
        self.calibration_error: str | None = None
        self.laser_reference: LaserReferenceModel = LaserReferenceModel()
        self.laser_reference_error: str | None = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.frame_condition = threading.Condition()
        self.state_lock = threading.RLock()
        self.latest_jpeg: bytes | None = None
        self.output_frame_id = 0
        self.last_input_frame_id = -1
        self.last_result: Any | None = None
        self.last_error: str | None = None
        self.processed_frames = 0
        self.skipped_frames = 0
        self.processing_times: deque[float] = deque(maxlen=120)
        self.processing_fps = 0.0
        self._camera_started_by_aiming = False
        self.last_source_generation: int | None = None
        self.last_result_capture_monotonic: float | None = None
        self.last_source_freshness = freshness(None, self.MAX_RESULT_AGE_MS)
        self._rebuild_pipeline()

    @property
    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def _resolve_path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else ROOT.parent / path

    def _load_calibration(self) -> None:
        self.calibration = None
        self.calibration_error = None
        path = self._resolve_path(self.settings.camera_calibration_path)
        if not path.exists():
            self.calibration_error = "未找到相机标定文件"
            return
        try:
            self.calibration = CameraCalibrationModel.load(path)
        except (OSError, KeyError, ValueError) as exc:
            self.calibration_error = str(exc)

    def _load_laser_reference(self) -> None:
        self.laser_reference = LaserReferenceModel()
        self.laser_reference_error = None
        path = self._resolve_path(self.settings.laser_reference_path)
        if not path.exists():
            self.laser_reference_error = "未找到激光参考标定文件"
            return
        try:
            self.laser_reference = LaserReferenceModel.load(path)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            self.laser_reference_error = str(exc)

    def _new_pipeline(self) -> AimingVisionPipeline:
        config = AimingVisionConfig()
        config.default_mode = self.settings.mode
        config.homography.board_width_mm = self.settings.board_width_mm
        config.homography.board_height_mm = self.settings.board_height_mm
        config.ring_planner.ring_radii_mm = tuple(self.settings.ring_radii_mm)
        config.ring_planner.seconds_per_ring = self.settings.seconds_per_ring
        config.ring_planner.dwell_seconds = self.settings.dwell_seconds
        config.ring_planner.loop = self.settings.ring_loop
        config.laser_detector.enabled = self.settings.laser_detection_enabled
        config.allow_reference_fallback = self.settings.allow_reference_fallback
        config.require_fresh_target = self.settings.require_fresh_target
        config.validate()
        return AimingVisionPipeline(config, laser_reference=self.laser_reference)

    def _rebuild_pipeline(self) -> None:
        self._load_calibration()
        self._load_laser_reference()
        self.pipeline = self._new_pipeline()

    def _reset_runtime(self) -> None:
        with self.state_lock:
            self.latest_jpeg = None
            self.output_frame_id = 0
            self.last_input_frame_id = -1
            self.last_result = None
            self.last_error = None
            self.processed_frames = 0
            self.skipped_frames = 0
            self.processing_times.clear()
            self.processing_fps = 0.0

    @staticmethod
    def _error_frame(frame: np.ndarray, message: str) -> np.ndarray:
        output = frame.copy()
        cv2.rectangle(output, (0, 0), (min(output.shape[1], 1400), 52), (20, 20, 20), -1)
        cv2.putText(output, message[:150], (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 180, 255), 2, cv2.LINE_AA)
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

    def _calibrated_frame(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.calibration is None:
            return frame, not self.settings.require_calibration
        if not self.calibration.matches(frame):
            return frame, not self.settings.require_calibration
        quality_allowed = self.calibration.control_ready or not self.settings.require_calibration
        return self.calibration.undistort(frame), quality_allowed

    def start(self) -> dict[str, Any]:
        if self.running:
            return self.status()
        self._reset_runtime()
        self._rebuild_pipeline()
        self.stop_event.clear()
        self._camera_started_by_aiming = acquire_video_source(self.camera_service, self.CONSUMER_ID)
        if self.gimbal_service is not None:
            self.gimbal_service.start()
        self.thread = threading.Thread(target=self._process_loop, name="aiming-target", daemon=True)
        self.thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        with self.frame_condition:
            self.frame_condition.notify_all()
        if self.thread and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=3)
        self.thread = None
        if self.pipeline is not None:
            self.pipeline.reset()
        if self.gimbal_service is not None:
            self.gimbal_service.stop()
        release_video_source(self.camera_service, self.CONSUMER_ID, self._camera_started_by_aiming)
        self._camera_started_by_aiming = False
        return self.status()

    def reset(self) -> dict[str, Any]:
        if self.pipeline is not None:
            self.pipeline.reset()
        with self.state_lock:
            self.last_result = None
            self.last_error = None
        return self.status()

    def _current_laser_calibration(self, *, require_board_height: bool) -> tuple[float, float, float | None]:
        """Read an actual laser observation from the newest processed frame."""
        if not self.running:
            raise RuntimeError("请先启动瞄准服务并等待当前帧")
        with self.state_lock:
            result = self.last_result
            if result is None:
                raise RuntimeError("还没有可用的当前帧")
            laser_pixel = result.laser_pixel
            laser_detected = bool(result.laser_detected)
            debug = result.debug if isinstance(result.debug, dict) else {}
            board_height = debug.get("board_height_px")
        if not laser_detected or laser_pixel is None:
            raise RuntimeError("当前帧未检测到实际激光点，请启用实时光斑并确保激光可见")
        u = _finite(laser_pixel[0], "当前激光 U", -1e6, 1e6)
        v = _finite(laser_pixel[1], "当前激光 V", -1e6, 1e6)
        if board_height is None:
            if require_board_height:
                raise RuntimeError("当前帧未检测到有效靶框高度")
            return u, v, None
        height = _finite(board_height, "当前靶纸高度", 1.0)
        return u, v, height

    def save_laser_reference_sample(self, data: dict[str, Any]) -> dict[str, Any]:
        use_current = _as_bool(data.get("use_current"), False)
        if use_current or not all(key in data for key in ("board_height_px", "u", "v")):
            u, v, board_height = self._current_laser_calibration(require_board_height=True)
            assert board_height is not None
        else:
            board_height = _finite(data.get("board_height_px"), "board_height_px", 1.0)
            u = _finite(data.get("u"), "u", -1e6, 1e6)
            v = _finite(data.get("v"), "v", -1e6, 1e6)
        was_running = self.running
        if was_running:
            self.stop()
        self.laser_reference.add_sample(board_height, (u, v))
        path = self._resolve_path(self.settings.laser_reference_path)
        self.laser_reference.save(path)
        self.laser_reference_error = None
        self._rebuild_pipeline()
        if was_running:
            self.start()
        return self.status()["laser_reference"]

    def save_laser_reference_default(self, data: dict[str, Any]) -> dict[str, Any]:
        use_current = _as_bool(data.get("use_current"), False)
        if use_current or not all(key in data for key in ("u", "v")):
            u, v, _ = self._current_laser_calibration(require_board_height=False)
        else:
            u = _finite(data.get("u"), "u", -1e6, 1e6)
            v = _finite(data.get("v"), "v", -1e6, 1e6)
        was_running = self.running
        if was_running:
            self.stop()
        self.laser_reference.default_pixel = (u, v)
        path = self._resolve_path(self.settings.laser_reference_path)
        self.laser_reference.save(path)
        self.laser_reference_error = None
        self._rebuild_pipeline()
        if was_running:
            self.start()
        return self.status()["laser_reference"]

    def update_settings(self, data: dict[str, Any]) -> dict[str, Any]:
        mode = str(data.get("mode", self.settings.mode)).lower()
        if mode not in {"center", "ring_time"}:
            raise ValueError("mode 必须是 center 或 ring_time")
        radii_data = data.get("ring_radii_mm", self.settings.ring_radii_mm)
        if isinstance(radii_data, str):
            try:
                radii = tuple(float(value.strip()) for value in radii_data.split(",") if value.strip())
            except ValueError as exc:
                raise ValueError("ring_radii_mm 无效") from exc
        else:
            radii = tuple(float(value) for value in radii_data)
        if not radii:
            raise ValueError("ring_radii_mm 不能为空")
        updated = AimingSettings(
            mode=mode,
            camera_calibration_path=str(data.get("camera_calibration_path", self.settings.camera_calibration_path)).strip(),
            laser_reference_path=str(data.get("laser_reference_path", self.settings.laser_reference_path)).strip(),
            require_calibration=_as_bool(data.get("require_calibration"), self.settings.require_calibration),
            laser_detection_enabled=_as_bool(data.get("laser_detection_enabled"), self.settings.laser_detection_enabled),
            allow_reference_fallback=_as_bool(data.get("allow_reference_fallback"), self.settings.allow_reference_fallback),
            require_fresh_target=_as_bool(data.get("require_fresh_target"), self.settings.require_fresh_target),
            board_width_mm=_finite(data.get("board_width_mm", self.settings.board_width_mm), "board_width_mm", 1.0),
            board_height_mm=_finite(data.get("board_height_mm", self.settings.board_height_mm), "board_height_mm", 1.0),
            ring_radii_mm=radii,
            seconds_per_ring=_finite(data.get("seconds_per_ring", self.settings.seconds_per_ring), "seconds_per_ring", 0.01),
            dwell_seconds=_finite(data.get("dwell_seconds", self.settings.dwell_seconds), "dwell_seconds", 0.0),
            ring_loop=_as_bool(data.get("ring_loop"), self.settings.ring_loop),
        )
        old_running = self.running
        if old_running:
            self.stop()
        self.settings = updated
        self._rebuild_pipeline()
        if old_running:
            self.start()
        return asdict(self.settings)

    @staticmethod
    def _result_payload(result: Any | None) -> dict[str, Any] | None:
        if result is None:
            return None
        control = asdict(result.control)
        payload: dict[str, Any] = {
            "detected": result.detected,
            "mode": result.mode.value,
            "board_corners": None if result.board_corners is None else np.asarray(result.board_corners).round(2).tolist(),
            "board_confidence": round(float(result.board_confidence), 4),
            "target_board_mm": result.target_board_mm,
            "target_pixel": result.target_pixel,
            "laser_pixel": result.laser_pixel,
            "laser_detected": result.laser_detected,
            "laser_observed": result.laser_observed,
            "laser_reference_calibrated": result.laser_reference_calibrated,
            "error_u": round(float(result.error_u), 3),
            "error_v": round(float(result.error_v), 3),
            "control": control,
            "raw_target_detected": result.raw_target_detected,
            "tracked_target_valid": result.tracked_target_valid,
            "homography_valid": result.homography_valid,
            "calibration_valid": result.calibration_valid,
            "control_allowed": result.control_allowed,
        }
        if result.ring_plan is not None:
            payload["ring_plan"] = asdict(result.ring_plan)
        else:
            payload["ring_plan"] = None
        debug = result.debug
        payload["debug"] = {
            "lost_frames": debug.get("lost_frames", 0),
            "mapping_valid": debug.get("mapping_valid", False),
            "board_height_px": debug.get("board_height_px"),
            "homography_condition_number": debug.get("homography_condition_number"),
        }
        laser_detection = debug.get("laser_detection")
        if laser_detection is not None:
            payload["debug"]["laser"] = {
                "confidence": round(float(laser_detection.confidence), 4),
                "area_px": round(float(laser_detection.area_px), 2),
                "distance_px": None if laser_detection.distance_px is None else round(float(laser_detection.distance_px), 2),
                "circularity": round(float(laser_detection.circularity), 4),
                "peak_value": round(float(laser_detection.peak_value), 2),
            }
        return payload

    def _processing_fps(self) -> float:
        if len(self.processing_times) < 2:
            return 0.0
        duration = self.processing_times[-1] - self.processing_times[0]
        return (len(self.processing_times) - 1) / duration if duration > 0 else 0.0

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
                if self.gimbal_service is not None:
                    self.gimbal_service.submit_normalized_control(0.0, 0.0, enable=False, laser_on=False, source="stale_video_source")
                self.stop_event.wait(0.03)
                continue
            if frame_freshness["stale"]:
                with self.state_lock:
                    self.last_result = None
                    self.last_error = "视频帧已过期，瞄准控制已禁止"
                if self.gimbal_service is not None:
                    self.gimbal_service.submit_normalized_control(0.0, 0.0, enable=False, laser_on=False, source="stale_video_source")
                self.stop_event.wait(0.03)
                continue
            input_id, timestamp, frame = packet.frame_id, packet.received_monotonic, packet.image
            if self.last_source_generation != packet.source_generation:
                if self.pipeline is not None:
                    self.pipeline.reset()
                self.last_source_generation = packet.source_generation
                last_seen = -1
            if input_id == last_seen:
                continue
            if last_seen >= 0 and input_id > last_seen + 1:
                with self.state_lock:
                    self.skipped_frames += input_id - last_seen - 1
            last_seen = input_id
            started = time.perf_counter()
            try:
                process_frame, calibration_valid = self._calibrated_frame(frame)
                assert self.pipeline is not None
                result = self.pipeline.process(process_frame, now=timestamp, calibration_valid=calibration_valid)
                annotated = result.processed_frame
                error = None
            except Exception as exc:
                result = None
                error = str(exc)
                annotated = self._error_frame(frame, f"Aiming error: {error}")
            completed = time.perf_counter()
            with self.state_lock:
                self.last_input_frame_id = input_id
                self.processed_frames += 1
                self.processing_times.append(completed)
                self.processing_fps = self._processing_fps()
                self.last_result = result
                self.last_error = error
                self.last_result_capture_monotonic = timestamp
            if self.gimbal_service is not None:
                if result is not None and result.control_allowed:
                    self.gimbal_service.submit_normalized_control(
                        result.control.pan,
                        result.control.tilt,
                        enable=True,
                        laser_on=False,
                        source="aiming_target",
                    )
                else:
                    self.gimbal_service.submit_normalized_control(
                        0.0,
                        0.0,
                        enable=False,
                        laser_on=False,
                        source="aiming_failsafe",
                    )
            preview_jpeg = self._publish(annotated)
            if event_bus.has_subscribers("result"):
                payload = self._result_payload(result) or {
                    "detected": False,
                    "control_allowed": False,
                    "error": error,
                }
                payload.update({
                    "source_id": packet.source_id,
                    "source_generation": packet.source_generation,
                    "frame_age_ms": frame_freshness["frame_age_ms"],
                    "result_stale": False,
                })
                event_bus.publish(
                    "result",
                    ResultEvent(
                        module="aiming_target",
                        input_frame_id=input_id,
                        capture_monotonic_ns=int(timestamp * 1_000_000_000),
                        emitted_monotonic_ns=time.monotonic_ns(),
                        emitted_wall_time_ns=time.time_ns(),
                        config_revision=config_revision(asdict(self.settings)),
                        payload=payload,
                        processing_ms=(completed - started) * 1000.0,
                        preview_jpeg=preview_jpeg,
                    ),
                )
            if error:
                time.sleep(0.1)

    def frames(self) -> Iterator[bytes]:
        last_id = -1
        while not self.stop_event.is_set():
            with self.frame_condition:
                self.frame_condition.wait_for(lambda: self.output_frame_id != last_id or self.stop_event.is_set(), timeout=1)
                jpeg, current_id = self.latest_jpeg, self.output_frame_id
            if jpeg is None:
                continue
            last_id = current_id
            yield b"--frame\r\nContent-Type: image/jpeg\r\n" + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n"

    def status(self) -> dict[str, Any]:
        with self.state_lock:
            result = self._result_payload(self.last_result)
            result_age_ms = None if self.last_result_capture_monotonic is None else max(
                0.0, (time.monotonic() - self.last_result_capture_monotonic) * 1000.0,
            )
            result_stale = bool(
                result is None or result_age_ms is None or result_age_ms > self.MAX_RESULT_AGE_MS
                or self.last_source_generation != self.last_source_freshness.get("source_generation")
            )
            if result is not None:
                result.update({
                    "source_generation": self.last_source_generation,
                    "result_age_ms": round(result_age_ms, 2),
                    "result_stale": result_stale,
                })
                if result_stale:
                    result["control_allowed"] = False
            return {
                "running": self.running,
                "camera": self.camera_service.status(),
                "settings": asdict(self.settings),
                "processed_frames": self.processed_frames,
                "skipped_frames": self.skipped_frames,
                "last_input_frame_id": self.last_input_frame_id,
                "processing_fps": round(self.processing_fps, 2),
                "last_error": self.last_error,
                "source_freshness": dict(self.last_source_freshness),
                "result_stale": result_stale,
                "calibration": {
                    "path": str(self._resolve_path(self.settings.camera_calibration_path)),
                    "available": self.calibration is not None,
                    "error": self.calibration_error,
                    "image_size": None if self.calibration is None else list(self.calibration.image_size),
                    "quality_pass": None if self.calibration is None else self.calibration.quality_pass,
                    "control_ready": bool(self.calibration and self.calibration.control_ready),
                    "rms_error_px": None if self.calibration is None else self.calibration.rms_error_px,
                    "mean_error_px": None if self.calibration is None else self.calibration.mean_error_px,
                    "max_error_px": None if self.calibration is None else self.calibration.max_error_px,
                },
                "laser_reference": {
                    "path": str(self._resolve_path(self.settings.laser_reference_path)),
                    "calibrated": self.laser_reference.calibrated,
                    "samples": len(self.laser_reference.samples),
                    "error": self.laser_reference_error,
                },
                "result": result,
                "gimbal": None if self.gimbal_service is None else self.gimbal_service.status(),
            }


def create_blueprint(service: AimingTargetService) -> Blueprint:
    page = Blueprint("aiming_target", __name__, url_prefix="/aiming-target", template_folder="templates", static_folder="static")

    def action(callback: Any, success: int = 200) -> Response:
        try:
            return jsonify(callback()), success
        except (RuntimeError, TypeError, ValueError, OSError) as exc:
            return jsonify({"error": str(exc)}), 400

    page.add_url_rule("/", "index", lambda: render_template("aiming_target/index.html", base_url=page.url_prefix))
    page.add_url_rule("/video_feed", "video_feed", lambda: Response(service.frames(), mimetype="multipart/x-mixed-replace; boundary=frame"))
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule("/api/health", "health", lambda: jsonify({"ok": True, "running": service.running}))
    page.add_url_rule("/api/start", "start", lambda: action(service.start), methods=["POST"])
    page.add_url_rule("/api/stop", "stop", lambda: action(service.stop), methods=["POST"])
    page.add_url_rule("/api/reset", "reset", lambda: action(service.reset), methods=["POST"])
    page.add_url_rule("/api/laser-reference/sample", "laser_reference_sample", lambda: action(lambda: service.save_laser_reference_sample(request.get_json(silent=True) or {})), methods=["POST"])
    page.add_url_rule("/api/laser-reference/default", "laser_reference_default", lambda: action(lambda: service.save_laser_reference_default(request.get_json(silent=True) or {})), methods=["POST"])
    page.add_url_rule("/api/settings", "settings", lambda: action(lambda: {"settings": service.update_settings(request.get_json(silent=True) or {})}), methods=["POST"])
    return page


def create_app(
    service: AimingTargetService | None = None,
    gimbal_service: GimbalControlService | None = None,
) -> Flask:
    camera = CameraCaptureService()
    aiming = service or AimingTargetService(camera, gimbal_service=gimbal_service)
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(aiming))
    return app
