"""浏览器相机采集与性能测试页面。"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, render_template, request, send_from_directory

from session_core.events import FrameEvent, event_bus

ROOT = Path(__file__).resolve().parent
CAPTURE_DIR = ROOT / "data" / "captures"
CAPTURE_NAME = re.compile(r"capture_(\d+)\.jpg")


@dataclass
class CaptureSettings:
    camera_backend: str = "picamera2"
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    fps: float = 60.0
    exposure: float = 0.0
    white_balance: float = 0.0
    gain: float = 0.0


class CameraCaptureService:
    READ_FAILURE_THRESHOLD = 5
    RECONNECT_INTERVAL_SECONDS = 1.0
    PREVIEW_FPS = 15.0

    def __init__(
        self,
        settings: CaptureSettings | None = None,
        capture_dir: Path = CAPTURE_DIR,
        synthetic: bool = False,
    ) -> None:
        self.settings = settings or CaptureSettings()
        self.capture_dir = Path(capture_dir).resolve()
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.synthetic = synthetic

        self.camera: Any | None = None
        self.active_backend: str | None = None
        self.thread: threading.Thread | None = None
        self.preview_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.state_lock = threading.RLock()
        self.frame_condition = threading.Condition(self.state_lock)
        self.latest_frame: np.ndarray | None = None
        self._latest_frame_timestamp = 0.0
        self.latest_jpeg: bytes | None = None
        self.frame_id = self.frame_count = 0
        self._preview_source: np.ndarray | None = None
        self._preview_source_id = 0
        self._preview_id = 0
        self._preview_consumers = 0
        self.dropped_frames = self.read_failures = 0
        self.reconnect_count = 0
        self.reconnecting = False
        self.camera_error: str | None = None
        self.timestamps: deque[float] = deque(maxlen=120)
        self.latencies: deque[float] = deque(maxlen=120)
        self._opencv_sets: dict[str, bool] = {}
        self._control_snapshot: dict[str, dict[str, Any]] = {}
        self._last_control_refresh = 0.0
        self._refresh_controls()

    @property
    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    @property
    def captures(self) -> list[Path]:
        return sorted(
            path for path in self.capture_dir.iterdir()
            if path.is_file() and CAPTURE_NAME.fullmatch(path.name)
        )

    def _reset_metrics(self) -> None:
        self.frame_id = self.frame_count = 0
        self.dropped_frames = self.read_failures = 0
        self.reconnect_count = 0
        self.reconnecting = False
        self.latest_frame = self.latest_jpeg = self._preview_source = None
        self._latest_frame_timestamp = 0.0
        self._preview_source_id = self._preview_id = 0
        self.timestamps.clear()
        self.latencies.clear()

    def _open_opencv(self) -> Any | None:
        api = cv2.CAP_V4L2 if os.name != "nt" else cv2.CAP_ANY
        camera = cv2.VideoCapture(self.settings.camera_index, api)
        if not camera.isOpened():
            camera.release()
            self.camera_error = f"无法打开摄像头 {self.settings.camera_index}"
            return None

        self._opencv_sets = {}
        # USB 摄像头在 YUYV 下常因带宽降帧，优先请求 MJPG。
        self._opencv_sets["fourcc"] = camera.set(
            cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")
        )
        for name, prop, value in (
            ("resolution", cv2.CAP_PROP_FRAME_WIDTH, self.settings.width),
            ("resolution", cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height),
            ("fps", cv2.CAP_PROP_FPS, self.settings.fps),
        ):
            self._opencv_sets[name] = camera.set(prop, value) or self._opencv_sets.get(name, False)
        self._opencv_sets["exposure"] = camera.set(
            cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if self.settings.exposure > 0 else 0.75
        )
        self._opencv_sets["white_balance"] = camera.set(
            cv2.CAP_PROP_AUTO_WB, 0 if self.settings.white_balance > 0 else 1
        )
        for name, prop, value in (
            ("exposure", cv2.CAP_PROP_EXPOSURE, self.settings.exposure),
            ("white_balance", cv2.CAP_PROP_WB_TEMPERATURE, self.settings.white_balance),
            ("gain", cv2.CAP_PROP_GAIN, self.settings.gain),
        ):
            if value > 0:
                self._opencv_sets[name] = camera.set(prop, value)
        return camera

    def _open_picamera2(self) -> Any | None:
        camera: Any | None = None
        try:
            from picamera2 import Picamera2

            camera = Picamera2()
            camera.configure(camera.create_video_configuration(
                main={"size": (self.settings.width, self.settings.height), "format": "RGB888"},
                controls={"FrameRate": self.settings.fps},
            ))
            camera.start()

            # 值为 0 时保留自动曝光或自动白平衡。
            controls: dict[str, Any] = {
                "AeEnable": self.settings.exposure <= 0 and self.settings.gain <= 0,
                "AwbEnable": self.settings.white_balance <= 0,
            }
            if self.settings.exposure > 0:
                controls["ExposureTime"] = int(self.settings.exposure)
            if self.settings.gain > 0:
                controls["AnalogueGain"] = float(self.settings.gain)
            if self.settings.white_balance > 0:
                controls["ColourTemperature"] = int(self.settings.white_balance)
            try:
                camera.set_controls(controls)
            except Exception as exc:
                self.camera_error = f"部分参数未应用：{exc}"
            return camera
        except ImportError:
            self.camera_error = "没有安装 Picamera2"
        except Exception as exc:
            self.camera_error = f"Picamera2 启动失败：{exc}"
        if camera is not None:
            self._release_camera_handle(camera, "picamera2")
        return None

    @staticmethod
    def _release_camera_handle(camera: Any | None, backend: str | None) -> None:
        if camera is None:
            return
        if backend == "picamera2":
            with suppress(Exception):
                camera.stop()
            with suppress(Exception):
                camera.close()
            return
        with suppress(Exception):
            camera.release()

    def _open_camera(self) -> Any | None:
        if self.synthetic:
            return None
        if self.settings.camera_backend == "opencv":
            return self._open_opencv()
        return self._open_picamera2()

    def _publish_placeholder(self, message: str) -> None:
        placeholder = np.full(
            (max(int(self.settings.height), 240), max(int(self.settings.width), 320), 3),
            (30, 36, 44),
            np.uint8,
        )
        cv2.putText(
            placeholder, message, (18, 34), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (80, 220, 140), 2, cv2.LINE_AA,
        )
        placeholder.setflags(write=False)
        with self.frame_condition:
            self.latest_frame = None
            self._latest_frame_timestamp = 0.0
            self._preview_source = placeholder
            self._preview_source_id += 1
            self.frame_condition.notify_all()

    def _mark_camera_lost(self, message: str) -> None:
        camera, backend = self.camera, self.active_backend
        self.camera = None
        self._release_camera_handle(camera, backend)
        with self.state_lock:
            self.reconnect_count += 1
            self.reconnecting = True
            self.camera_error = message
            self.latest_frame = None
        self._refresh_controls()
        self._publish_placeholder(message)

    @staticmethod
    def _valid_control(value: Any) -> bool:
        try:
            return value is not None and math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    def _row(self, mode: str | None, requested: Any, actual: Any, unit: str = "") -> dict[str, Any]:
        return {"mode": mode, "requested": requested, "actual": actual, "unit": unit}

    def _refresh_controls(self) -> None:
        settings = self.settings
        requested = {
            "resolution": {"width": settings.width, "height": settings.height},
            "fps": settings.fps, "exposure": settings.exposure,
            "white_balance": settings.white_balance, "gain": settings.gain,
        }
        rows = {name: self._row(None, value, None) for name, value in requested.items()}
        rows["resolution"]["unit"] = "px"
        rows["fps"]["unit"] = "fps"
        rows["exposure"]["unit"] = "us" if self.active_backend == "picamera2" else "driver"
        rows["white_balance"]["unit"] = "K"
        rows["gain"]["unit"] = "x"

        if self.synthetic:
            actual_resolution = requested["resolution"] if self.running else None
            actual_fps = settings.fps if self.running else None
            rows["resolution"] = self._row("manual", requested["resolution"], actual_resolution, "px")
            rows["fps"] = self._row("manual", requested["fps"], actual_fps, "fps")
            for name in ("exposure", "white_balance", "gain"):
                rows[name]["mode"] = "unsupported"
        elif self.camera is not None and self.active_backend == "opencv":
            def get(prop: int) -> Any:
                try:
                    return self.camera.get(prop)
                except Exception:
                    return None

            width, height = get(cv2.CAP_PROP_FRAME_WIDTH), get(cv2.CAP_PROP_FRAME_HEIGHT)
            camera_fps = get(cv2.CAP_PROP_FPS)
            exposure = get(cv2.CAP_PROP_EXPOSURE)
            white_balance = get(cv2.CAP_PROP_WB_TEMPERATURE)
            gain = get(cv2.CAP_PROP_GAIN)
            rows["resolution"] = self._row(
                "manual" if self._valid_control(width) and self._valid_control(height) else "unsupported",
                requested["resolution"], {"width": int(width), "height": int(height)} if self._valid_control(width) and self._valid_control(height) else None, "px",
            )
            rows["fps"] = self._row("manual" if self._valid_control(camera_fps) else "unsupported", requested["fps"], camera_fps, "fps")
            rows["exposure"] = self._row(
                "auto" if settings.exposure <= 0 and self._valid_control(exposure) else "manual" if self._opencv_sets.get("exposure") and self._valid_control(exposure) else "unsupported",
                requested["exposure"], exposure, "driver",
            )
            rows["white_balance"] = self._row(
                "auto" if settings.white_balance <= 0 and self._valid_control(white_balance) else "manual" if self._opencv_sets.get("white_balance") and self._valid_control(white_balance) else "unsupported",
                requested["white_balance"], white_balance, "K",
            )
            rows["gain"] = self._row(
                "auto" if settings.gain <= 0 and self._valid_control(gain) else "manual" if self._opencv_sets.get("gain") and self._valid_control(gain) else "unsupported",
                requested["gain"], gain, "x",
            )
        elif self.camera is not None and self.active_backend == "picamera2":
            try:
                supported = self.camera.camera_controls
                metadata = self.camera.capture_metadata()
            except Exception:
                supported, metadata = {}, {}
            try:
                size = self.camera.camera_configuration().get("main", {}).get("size")
                actual_resolution = {"width": int(size[0]), "height": int(size[1])} if size else None
            except Exception:
                actual_resolution = None
            rows["resolution"] = self._row("manual", requested["resolution"], actual_resolution, "px")
            rows["fps"] = self._row("manual", requested["fps"], metadata.get("FrameRate"), "fps")
            rows["exposure"] = self._row(
                "auto" if settings.exposure <= 0 and metadata.get("AeEnable") is not False and "AeEnable" in supported else "manual" if settings.exposure > 0 and "ExposureTime" in supported else "unsupported",
                requested["exposure"], metadata.get("ExposureTime"), "us",
            )
            rows["white_balance"] = self._row(
                "auto" if settings.white_balance <= 0 and metadata.get("AwbEnable") is not False and "AwbEnable" in supported else "manual" if settings.white_balance > 0 and "ColourTemperature" in supported else "unsupported",
                requested["white_balance"], metadata.get("ColourTemperature"), "K",
            )
            rows["gain"] = self._row(
                "auto" if settings.gain <= 0 and "AnalogueGain" in supported else "manual" if "AnalogueGain" in supported else "unsupported",
                requested["gain"], metadata.get("AnalogueGain"), "x",
            )
        self._control_snapshot = rows
        self._last_control_refresh = time.monotonic()

    def start(self) -> None:
        if self.running:
            return
        self.stop_event.clear()
        self.camera_error = None
        self._reset_metrics()
        self.active_backend = "synthetic" if self.synthetic else self.settings.camera_backend
        self.camera = self._open_camera()
        self.thread = threading.Thread(target=self._capture_loop, name="camera-capture", daemon=True)
        self.preview_thread = threading.Thread(
            target=self._preview_loop, name="camera-preview", daemon=True,
        )
        self.thread.start()
        self.preview_thread.start()
        self._refresh_controls()

    def stop(self) -> None:
        self.stop_event.set()
        with self.frame_condition:
            self.frame_condition.notify_all()
        if self.thread and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=2)
        if (
            self.preview_thread
            and self.preview_thread.is_alive()
            and self.preview_thread is not threading.current_thread()
        ):
            self.preview_thread.join(timeout=2)

        camera, backend = self.camera, self.active_backend
        self.camera = self.thread = self.preview_thread = self.active_backend = None
        self._refresh_controls()
        self._release_camera_handle(camera, backend)

    def _read_frame(self) -> np.ndarray | None:
        if self.synthetic:
            frame = np.full((self.settings.height, self.settings.width, 3), (42, 48, 58), np.uint8)
            x = (self.frame_count * 7) % max(self.settings.width - 100, 1)
            y = self.settings.height // 3
            cv2.rectangle(frame, (x, y), (x + 100, y + 100), (70, 180, 230), -1)
            return frame
        if self.camera is None:
            return None
        try:
            if self.active_backend == "picamera2":
                rgb = self.camera.capture_array("main")
                return None if rgb is None else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            success, frame = self.camera.read()
            return frame if success else None
        except Exception as exc:
            self.camera_error = f"读取摄像头失败：{exc}"
            return None

    def _actual_fps(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        duration = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / duration if duration > 0 else 0.0

    def _record_frame(self, timestamp: float, latency_ms: float) -> float:
        with self.state_lock:
            if self.timestamps:
                gap = timestamp - self.timestamps[-1]
                expected = 1 / max(self.settings.fps, 1)
                # 无硬件帧号时，按目标帧间隔估算丢帧。
                if gap > expected * 1.5:
                    self.dropped_frames += max(1, round(gap / expected) - 1)
            self.timestamps.append(timestamp)
            self.latencies.append(latency_ms)
            self.frame_count += 1
            return self._actual_fps()

    def _store_frame(self, frame: np.ndarray, timestamp: float) -> np.ndarray:
        shared = np.ascontiguousarray(frame)
        shared.setflags(write=False)
        with self.frame_condition:
            self.latest_frame = shared
            self._latest_frame_timestamp = timestamp
            self.frame_id = self.frame_count
            self._preview_source = shared
            self._preview_source_id += 1
            self.frame_condition.notify_all()
        return shared

    def _preview_loop(self) -> None:
        last_source_id = -1
        next_encode_at = 0.0
        while not self.stop_event.is_set():
            with self.frame_condition:
                self.frame_condition.wait_for(
                    lambda: self.stop_event.is_set()
                    or (
                        self._preview_consumers > 0
                        and self._preview_source is not None
                        and self._preview_source_id != last_source_id
                    ),
                    timeout=0.25,
                )
                if self.stop_event.is_set():
                    break
                source = self._preview_source
                source_id = self._preview_source_id
                has_consumers = self._preview_consumers > 0

            if time.monotonic() - self._last_control_refresh >= 1:
                try:
                    self._refresh_controls()
                except Exception as exc:
                    self.camera_error = f"读取控制状态失败：{exc}"

            if not has_consumers or source is None or source_id == last_source_id:
                continue
            delay = next_encode_at - time.monotonic()
            if delay > 0 and self.stop_event.wait(delay):
                break

            preview = source.copy()
            with self.state_lock:
                is_live_frame = source is self.latest_frame
                fps = self._actual_fps()
                latency = self.latencies[-1] if self.latencies else 0.0
            if is_live_frame:
                cv2.putText(
                    preview, f"FPS {fps:.1f}  Read {latency:.1f} ms", (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 220, 140), 2, cv2.LINE_AA,
                )
            ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                with self.frame_condition:
                    self.latest_jpeg = encoded.tobytes()
                    self._preview_id += 1
                    last_source_id = source_id
                    self.frame_condition.notify_all()
            next_encode_at = time.monotonic() + 1 / self.PREVIEW_FPS

    def _capture_loop(self) -> None:
        next_frame = time.perf_counter()
        next_open_at = 0.0
        next_placeholder_at = 0.0
        consecutive_failures = 0
        while not self.stop_event.is_set():
            if not self.synthetic and self.camera is None:
                now = time.monotonic()
                if now >= next_open_at:
                    camera = self._open_camera()
                    if camera is not None:
                        self.camera = camera
                        self._refresh_controls()
                        next_open_at = 0.0
                    else:
                        self.reconnecting = True
                        next_open_at = now + self.RECONNECT_INTERVAL_SECONDS
                if self.camera is None:
                    if now >= next_placeholder_at:
                        self._publish_placeholder(self.camera_error or "Camera unavailable; waiting to reconnect")
                        next_placeholder_at = now + 0.5
                    wait_for = max(0.05, min(next_open_at - now, 0.5))
                    self.stop_event.wait(wait_for)
                    continue

            started = time.perf_counter()
            frame = self._read_frame()
            finished = time.perf_counter()
            if frame is None:
                consecutive_failures += 1
                with self.state_lock:
                    self.read_failures += 1
                if consecutive_failures >= self.READ_FAILURE_THRESHOLD:
                    self._mark_camera_lost(self.camera_error or "Camera read failed; waiting to reconnect")
                    consecutive_failures = 0
                    next_open_at = time.monotonic() + self.RECONNECT_INTERVAL_SECONDS
                    next_placeholder_at = 0.0
                else:
                    self.stop_event.wait(0.02)
                continue

            with self.state_lock:
                if self.reconnecting:
                    self.camera_error = None
                    self.reconnecting = False
            consecutive_failures = 0
            latency = (finished - started) * 1000
            self._record_frame(finished, latency)
            shared_frame = self._store_frame(frame, finished)
            if event_bus.has_subscribers("frame"):
                event_bus.publish(
                    "frame",
                    FrameEvent(
                        source_id=f"{self.active_backend or self.settings.camera_backend}:{self.settings.camera_index}",
                        frame_id=self.frame_count,
                        capture_monotonic_ns=int(finished * 1_000_000_000),
                        capture_wall_time_ns=time.time_ns(),
                        image=shared_frame,
                        settings=asdict(self.settings),
                    ),
                )
            if self.synthetic:
                next_frame += 1 / max(self.settings.fps, 1)
                time.sleep(max(0, next_frame - time.perf_counter()))

    def frames(self) -> Iterator[bytes]:
        last_id = -1
        with self.frame_condition:
            self._preview_consumers += 1
            self.frame_condition.notify_all()
        try:
            while not self.stop_event.is_set():
                with self.frame_condition:
                    self.frame_condition.wait_for(
                        lambda: self._preview_id != last_id or self.stop_event.is_set(), timeout=1
                    )
                    jpeg, last_id = self.latest_jpeg, self._preview_id
                if jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n" + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n"
        finally:
            with self.frame_condition:
                self._preview_consumers = max(0, self._preview_consumers - 1)
                self.frame_condition.notify_all()

    def update_settings(self, data: dict[str, Any]) -> dict[str, Any]:
        backend = str(data.get("camera_backend", self.settings.camera_backend)).lower()
        if backend not in {"opencv", "picamera2"}:
            raise ValueError("camera_backend 必须是 opencv 或 picamera2")
        fields: dict[str, tuple[type[int] | type[float], float]] = {
            "camera_index": (int, 0), "width": (int, 160),
            "height": (int, 120), "fps": (float, 1),
            "exposure": (float, 0), "white_balance": (float, 0),
            "gain": (float, 0),
        }
        values: dict[str, int | float] = {}
        for name, (cast, minimum) in fields.items():
            value = cast(data.get(name, getattr(self.settings, name)))
            if not math.isfinite(float(value)) or value < minimum:
                raise ValueError(f"{name} 无效")
            values[name] = value

        was_running = self.running
        if was_running:
            self.stop()
        self.settings = CaptureSettings(camera_backend=backend, **values)
        if was_running:
            self.start()
        return asdict(self.settings)

    def save_frame(self) -> dict[str, Any]:
        with self.state_lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
        if frame is None or not self.running or (self.camera is None and not self.synthetic):
            raise RuntimeError("尚未获取到有效摄像头画面")
        numbers = [int(CAPTURE_NAME.fullmatch(path.name).group(1)) for path in self.captures]
        path = self.capture_dir / f"capture_{max(numbers, default=0) + 1:03d}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError("保存图片失败")
        return {"name": path.name, "count": len(self.captures)}

    def latest_frame_copy(self) -> np.ndarray | None:
        """Return a copy of the most recent frame for other debug pages."""
        with self.state_lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def latest_frame_snapshot(self) -> tuple[int, float, np.ndarray] | None:
        """Return the latest frame id, timestamp, and shared read-only image."""
        with self.state_lock:
            if self.latest_frame is None:
                return None
            return self.frame_id, self._latest_frame_timestamp, self.latest_frame

    def wait_for_frame(
        self, last_frame_id: int | None, timeout: float | None = 1.0,
    ) -> tuple[int, float, np.ndarray] | None:
        """Block until a newer shared read-only frame is available."""
        with self.frame_condition:
            ready = self.frame_condition.wait_for(
                lambda: self.stop_event.is_set()
                or (
                    self.latest_frame is not None
                    and (last_frame_id is None or self.frame_id != last_frame_id)
                ),
                timeout=timeout,
            )
            if (
                not ready
                or self.latest_frame is None
                or (last_frame_id is not None and self.frame_id == last_frame_id)
            ):
                return None
            return self.frame_id, self._latest_frame_timestamp, self.latest_frame

    def delete_capture(self, name: str) -> dict[str, Any]:
        path = self.capture_dir / name
        if not CAPTURE_NAME.fullmatch(name) or not path.is_file():
            raise ValueError("图片不存在")
        path.unlink()
        return {"deleted": name, "count": len(self.captures)}

    def status(self) -> dict[str, Any]:
        with self.state_lock:
            timestamps, latencies = list(self.timestamps), list(self.latencies)
            controls = {name: row.copy() for name, row in self._control_snapshot.items()}
            state = {
                "frame_count": self.frame_count, "dropped_frames": self.dropped_frames,
                "read_failures": self.read_failures, "camera_error": self.camera_error,
                "reconnecting": self.reconnecting,
                "reconnect_count": self.reconnect_count,
                "frame_ready": self.latest_frame is not None, "actual_fps": round(self._actual_fps(), 2),
            }
        intervals = [(b - a) * 1000 for a, b in zip(timestamps, timestamps[1:])]
        def mean(values: list[float]) -> float:
            return round(sum(values) / len(values), 2) if values else 0

        paths = self.captures
        if "fps" in controls:
            controls["fps"]["actual"] = round(self._actual_fps(), 2) if self.running and self.frame_count else None
        return state | {
            "running": self.running, "active_backend": self.active_backend,
            "read_latency_ms": mean(latencies), "max_latency_ms": round(max(latencies), 2) if latencies else 0,
            "frame_interval_ms": mean(intervals), "capture_count": len(paths),
            "captures": [path.name for path in paths], "settings": asdict(self.settings),
            "controls": controls,
        }


def create_blueprint(service: CameraCaptureService | None = None) -> Blueprint:
    service = service or CameraCaptureService()
    page = Blueprint(
        "camera_capture", __name__, url_prefix="/camera-capture",
        template_folder="templates", static_folder="static",
    )

    def action(callback: Callable[[], Any], success: int = 200, error: int = 400) -> Response:
        try:
            return jsonify(callback()), success
        except (RuntimeError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), error

    def control(method: str) -> Response:
        acquire = getattr(service, "acquire", None)
        release = getattr(service, "release", None)
        if method == "start" and callable(acquire):
            acquire("camera_capture_page")
        elif method == "stop" and callable(release):
            release("camera_capture_page")
        else:
            getattr(service, method)()
        return jsonify(service.status())

    page.add_url_rule(
        "/", "index",
        lambda: render_template("camera_capture/index.html", base_url=page.url_prefix),
    )
    page.add_url_rule(
        "/video_feed", "video_feed",
        lambda: Response(service.frames(), mimetype="multipart/x-mixed-replace; boundary=frame"),
    )
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule("/api/start", "start", lambda: control("start"), methods=["POST"])
    page.add_url_rule("/api/stop", "stop", lambda: control("stop"), methods=["POST"])
    page.add_url_rule(
        "/api/settings", "settings",
        lambda: action(lambda: {"settings": service.update_settings(request.get_json(silent=True) or {})}),
        methods=["POST"],
    )
    page.add_url_rule("/api/capture", "capture", lambda: action(service.save_frame, 201, 409), methods=["POST"])
    page.add_url_rule(
        "/api/captures/<name>", "delete_capture",
        lambda name: action(lambda: service.delete_capture(name), error=404), methods=["DELETE"],
    )
    page.add_url_rule(
        "/captures/<path:name>", "capture_file",
        lambda name: send_from_directory(service.capture_dir, name),
    )

    return page
