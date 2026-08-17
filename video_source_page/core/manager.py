"""Shared latest-frame service with source switching and reconnect supervision."""

from __future__ import annotations

import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from camera_capture_page.app import CameraCaptureService
from session_core.events import FrameEvent, event_bus

from .models import FramePacket, SourceFrame, SourceInfo, VideoSourceSettings
from .sources import EndOfSource, FfmpegVideoSource, SourceError, SourceStalled, VideoSource

ROOT = Path(__file__).resolve().parents[1]
MEDIA_ROOT = ROOT / "data" / "videos"
PROFILE_ROOT = ROOT / "profiles"
CAPTURE_NAME = re.compile(r"capture_(\d+)\.jpg")
SourceFactory = Callable[[VideoSourceSettings, Path], VideoSource]


class VideoSourceManager:
    """Expose all video inputs through the legacy shared-camera contract."""

    MANUAL_LEASE = "manual"
    STABLE_RESET_SECONDS = 10.0

    def __init__(
        self,
        local_service: CameraCaptureService,
        settings: VideoSourceSettings | None = None,
        *,
        media_root: Path = MEDIA_ROOT,
        source_factory: SourceFactory | None = None,
    ) -> None:
        self.local_service = local_service
        self.settings = settings or VideoSourceSettings()
        self.settings.validate()
        self.media_root = Path(media_root).resolve()
        self.media_root.mkdir(parents=True, exist_ok=True)
        self.source_factory = source_factory or (lambda values, root: FfmpegVideoSource(values, root))

        self._lifecycle_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._frame_condition = threading.Condition(self._state_lock)
        self._source_lock = threading.RLock()
        self._leases: set[str] = set()
        self._thread: threading.Thread | None = None
        self._preview_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._source: VideoSource | None = None
        self._source_info: SourceInfo | None = None

        self.state = "stopped"
        self.last_error: str | None = None
        self.source_generation = 0
        self.frame_count = 0
        self.estimated_drops = 0
        self.read_failures = 0
        self.reconnect_count = 0
        self._latest_packet: FramePacket | None = None
        self._latest_jpeg: bytes | None = None
        self._preview_source: np.ndarray | None = None
        self._preview_source_id = 0
        self._preview_id = 0
        self._preview_consumers = 0
        self._connected_since: float | None = None
        self._timestamps: deque[float] = deque(maxlen=180)
        self._read_wait_ms: deque[float] = deque(maxlen=180)

    @property
    def capture_dir(self) -> Path:
        return self.local_service.capture_dir

    @property
    def captures(self) -> list[Path]:
        return self.local_service.captures

    @property
    def running(self) -> bool:
        if self.settings.kind == "local":
            return self.local_service.running
        return bool(self._thread and self._thread.is_alive() and not self._stop_event.is_set())

    @property
    def leases(self) -> tuple[str, ...]:
        with self._lifecycle_lock:
            return tuple(sorted(self._leases))

    def _reset_metrics(self) -> None:
        with self._state_lock:
            self.frame_count = 0
            self.estimated_drops = 0
            self.read_failures = 0
            self.reconnect_count = 0
            self.last_error = None
            self._latest_packet = None
            self._latest_jpeg = None
            self._preview_source = None
            self._preview_source_id = self._preview_id = 0
            self._source_info = None
            self._timestamps.clear()
            self._read_wait_ms.clear()
            self._connected_since = None

    def _set_state(self, state: str, error: str | None = None) -> None:
        with self._state_lock:
            self.state = state
            self.last_error = error

    def _publish_placeholder(self, message: str) -> None:
        width = self.settings.output_width or self.local_service.settings.width or 640
        height = self.settings.output_height or self.local_service.settings.height or 360
        width, height = max(320, int(width)), max(240, int(height))
        frame = np.full((height, width, 3), (30, 36, 44), np.uint8)
        cv2.putText(frame, message[:72], (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (90, 210, 230), 2, cv2.LINE_AA)
        frame.setflags(write=False)
        with self._frame_condition:
            self._latest_packet = None
            self._preview_source = frame
            self._preview_source_id += 1
            self._frame_condition.notify_all()

    def _actual_fps(self) -> float:
        with self._state_lock:
            timestamps = list(self._timestamps)
        if len(timestamps) < 2:
            return 0.0
        duration = timestamps[-1] - timestamps[0]
        return (len(timestamps) - 1) / duration if duration > 0 else 0.0

    def _publish(self, value: SourceFrame, read_wait_ms: float) -> None:
        frame = np.ascontiguousarray(value.image)
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise SourceError("视频源返回了无效 BGR 图像")
        frame.setflags(write=False)
        timestamp = float(value.received_monotonic)
        with self._frame_condition:
            if self._timestamps:
                expected_fps = self.settings.output_fps or self.settings.expected_fps
                if expected_fps <= 0 and self._source_info is not None:
                    expected_fps = self._source_info.fps
                if expected_fps > 0:
                    gap = timestamp - self._timestamps[-1]
                    expected = 1.0 / expected_fps
                    if gap > expected * 1.5:
                        self.estimated_drops += max(1, round(gap / expected) - 1)
            self._timestamps.append(timestamp)
            self._read_wait_ms.append(read_wait_ms)
            self.frame_count += 1
            packet = FramePacket(
                frame_id=self.frame_count,
                source_id=self.settings.source_id,
                source_generation=self.source_generation,
                received_monotonic=timestamp,
                wall_timestamp=time.time(),
                image=frame,
                source_pts_seconds=value.source_pts_seconds,
            )
            self._latest_packet = packet
            self._preview_source = frame
            self._preview_source_id += 1
            self.state = "streaming"
            self.last_error = None
            self._frame_condition.notify_all()

        if event_bus.has_subscribers("frame"):
            event_bus.publish(
                "frame",
                FrameEvent(
                    source_id=packet.source_id,
                    frame_id=packet.frame_id,
                    capture_monotonic_ns=int(packet.received_monotonic * 1_000_000_000),
                    capture_wall_time_ns=int(packet.wall_timestamp * 1_000_000_000),
                    image=frame,
                    settings=self.settings.to_dict(redact=True),
                ),
            )

    def _preview_worker(self) -> None:
        last_source_id = -1
        next_encode_at = 0.0
        while not self._stop_event.is_set():
            with self._frame_condition:
                self._frame_condition.wait_for(
                    lambda: self._stop_event.is_set()
                    or (
                        self._preview_consumers > 0
                        and self._preview_source is not None
                        and self._preview_source_id != last_source_id
                    ),
                    timeout=0.5,
                )
                if self._stop_event.is_set():
                    break
                source = self._preview_source
                source_id = self._preview_source_id
                has_consumers = self._preview_consumers > 0

            if not has_consumers or source is None or source_id == last_source_id:
                continue
            delay = next_encode_at - time.monotonic()
            if delay > 0 and self._stop_event.wait(delay):
                break

            preview = source.copy()
            label = f"{self.settings.kind.upper()}  FPS {self._actual_fps():.1f}"
            cv2.putText(
                preview, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.68, (80, 220, 140), 2, cv2.LINE_AA,
            )
            ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                with self._frame_condition:
                    self._latest_jpeg = encoded.tobytes()
                    self._preview_id += 1
                    last_source_id = source_id
                    self._frame_condition.notify_all()
            next_encode_at = time.monotonic() + 1.0 / self.settings.preview_fps

    def _worker(self) -> None:
        attempt = 0
        try:
            while not self._stop_event.is_set():
                # Keep the most recent error visible while the next connection
                # attempt is in progress; clear it only after a successful open.
                with self._state_lock:
                    self.state = "connecting"
                self._publish_placeholder("Connecting to video source")
                source = self.source_factory(self.settings, self.media_root)
                with self._source_lock:
                    self._source = source
                connected_at = 0.0
                try:
                    source.open()
                    if source.info is None:
                        raise SourceError("视频源未报告分辨率")
                    with self._state_lock:
                        self._source_info = source.info
                        self.source_generation += 1
                        self._connected_since = time.monotonic()
                        connected_at = self._connected_since
                        self.state = "streaming"
                        self.last_error = None
                    received_on_connection = 0
                    while not self._stop_event.is_set():
                        started = time.perf_counter()
                        read_timeout = (
                            self.settings.open_timeout_seconds
                            if received_on_connection == 0
                            else self.settings.stall_timeout_seconds
                        )
                        value = source.read(read_timeout)
                        read_wait_ms = (time.perf_counter() - started) * 1000.0
                        self._publish(value, read_wait_ms)
                        received_on_connection += 1
                        if connected_at and time.monotonic() - connected_at >= self.STABLE_RESET_SECONDS:
                            attempt = 0
                except EndOfSource as exc:
                    self._set_state("ended", str(exc))
                    self._publish_placeholder("Video file ended")
                    break
                except (OSError, SourceError, SourceStalled, ValueError) as exc:
                    if self._stop_event.is_set():
                        break
                    with self._state_lock:
                        self.read_failures += 1
                        self.reconnect_count += 1
                    delay = min(
                        self.settings.reconnect_initial_seconds * (2 ** min(attempt, 12)),
                        self.settings.reconnect_max_seconds,
                    )
                    # Retry jitter is not used for a security decision.
                    delay *= random.uniform(0.9, 1.1)  # nosec B311
                    attempt += 1
                    self._set_state("backoff", str(exc))
                    self._publish_placeholder(f"Stream lost; retry in {delay:.1f}s")
                    if self._stop_event.wait(delay):
                        break
                finally:
                    source.close()
                    with self._source_lock:
                        if self._source is source:
                            self._source = None
        finally:
            if self.state not in {"ended", "stopped"}:
                self._set_state("stopped")

    def _start_current(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._reset_metrics()
        if self.settings.kind == "local":
            self.local_service.start()
            with self._state_lock:
                self.source_generation += 1
                self.state = "streaming" if self.local_service.status().get("frame_ready") else "connecting"
            return
        self._thread = threading.Thread(target=self._worker, name="video-source-supervisor", daemon=True)
        self._preview_thread = threading.Thread(
            target=self._preview_worker, name="video-source-preview", daemon=True,
        )
        self._thread.start()
        self._preview_thread.start()

    def _stop_current(self) -> None:
        self._stop_event.set()
        with self._frame_condition:
            self._frame_condition.notify_all()
        with self._source_lock:
            source = self._source
        if source is not None:
            source.close()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        self._thread = None
        preview_thread = self._preview_thread
        if (
            preview_thread is not None
            and preview_thread.is_alive()
            and preview_thread is not threading.current_thread()
        ):
            preview_thread.join(timeout=3.0)
        self._preview_thread = None
        if self.settings.kind == "local":
            self.local_service.stop()
        with self._state_lock:
            self._latest_packet = None
            self.state = "stopped"
        with self._frame_condition:
            self._frame_condition.notify_all()

    def acquire(self, consumer_id: str) -> None:
        name = str(consumer_id).strip()
        if not name:
            raise ValueError("consumer_id 不能为空")
        with self._lifecycle_lock:
            self._leases.add(name)
            if not self.running:
                self._start_current()

    def release(self, consumer_id: str) -> None:
        name = str(consumer_id).strip()
        with self._lifecycle_lock:
            self._leases.discard(name)
            if not self._leases:
                self._stop_current()

    def start(self) -> None:
        self.acquire(self.MANUAL_LEASE)

    def stop(self) -> None:
        self.release(self.MANUAL_LEASE)

    def shutdown(self) -> None:
        with self._lifecycle_lock:
            self._leases.clear()
            self._stop_current()

    def configure(self, values: dict[str, Any]) -> dict[str, Any]:
        updated = VideoSourceSettings.from_mapping(values, self.settings)
        with self._lifecycle_lock:
            should_restart = bool(self._leases)
            self._stop_current()
            self.settings = updated
            self._reset_metrics()
            if should_restart:
                self._start_current()
        return self.settings.to_dict()

    def latest_frame_packet(self) -> FramePacket | None:
        if self.settings.kind == "local":
            snapshot = self.local_service.latest_frame_snapshot()
            if snapshot is None:
                return None
            frame_id, timestamp, frame = snapshot
            return FramePacket(
                frame_id=frame_id,
                source_id=self.settings.source_id,
                source_generation=self.source_generation,
                received_monotonic=timestamp,
                wall_timestamp=time.time() - max(0.0, time.monotonic() - timestamp),
                image=frame,
            )
        with self._state_lock:
            packet = self._latest_packet
            if packet is None:
                return None
            return FramePacket(
                packet.frame_id, packet.source_id, packet.source_generation,
                packet.received_monotonic, packet.wall_timestamp, packet.image,
                packet.source_pts_seconds,
            )

    def latest_frame_snapshot(self) -> tuple[int, float, np.ndarray] | None:
        packet = self.latest_frame_packet()
        if packet is None:
            return None
        return packet.frame_id, packet.received_monotonic, packet.image

    def wait_for_frame(
        self, last_frame_id: int | None, timeout: float | None = 1.0,
    ) -> FramePacket | None:
        """Block until a new shared read-only frame is available."""
        if self.settings.kind == "local":
            snapshot = self.local_service.wait_for_frame(last_frame_id, timeout)
            if snapshot is None:
                return None
            frame_id, timestamp, frame = snapshot
            return FramePacket(
                frame_id=frame_id,
                source_id=self.settings.source_id,
                source_generation=self.source_generation,
                received_monotonic=timestamp,
                wall_timestamp=time.time() - max(0.0, time.monotonic() - timestamp),
                image=frame,
            )

        with self._frame_condition:
            ready = self._frame_condition.wait_for(
                lambda: self._stop_event.is_set()
                or (
                    self._latest_packet is not None
                    and (
                        last_frame_id is None
                        or self._latest_packet.frame_id != last_frame_id
                    )
                ),
                timeout=timeout,
            )
            packet = self._latest_packet
            if (
                not ready
                or packet is None
                or (last_frame_id is not None and packet.frame_id == last_frame_id)
            ):
                return None
            return FramePacket(
                packet.frame_id, packet.source_id, packet.source_generation,
                packet.received_monotonic, packet.wall_timestamp, packet.image,
                packet.source_pts_seconds,
            )

    def latest_frame_copy(self) -> np.ndarray | None:
        packet = self.latest_frame_packet()
        return None if packet is None else packet.image.copy()

    def frame_metadata(self, max_age_ms: float | None = None) -> dict[str, Any]:
        packet = self.latest_frame_packet()
        threshold = self.settings.max_frame_age_ms if max_age_ms is None else float(max_age_ms)
        if packet is None:
            return {
                "source_id": self.settings.source_id, "source_generation": self.source_generation,
                "frame_id": None, "frame_age_ms": None, "max_age_ms": threshold, "stale": True,
            }
        age = packet.age_ms(time.monotonic())
        return {
            "source_id": packet.source_id, "source_generation": packet.source_generation,
            "frame_id": packet.frame_id, "frame_age_ms": round(age, 2),
            "max_age_ms": threshold, "stale": age > threshold,
        }

    def frames(self) -> Iterator[bytes]:
        if self.settings.kind == "local":
            yield from self.local_service.frames()
            return
        last_id = -1
        with self._frame_condition:
            self._preview_consumers += 1
            self._frame_condition.notify_all()
        try:
            while self.running or self.state in {"connecting", "backoff", "streaming"}:
                with self._frame_condition:
                    self._frame_condition.wait_for(
                        lambda: self._preview_id != last_id or not self.running,
                        timeout=1.0,
                    )
                    jpeg, last_id = self._latest_jpeg, self._preview_id
                if jpeg:
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        + jpeg + b"\r\n"
                    )
        finally:
            with self._frame_condition:
                self._preview_consumers = max(0, self._preview_consumers - 1)
                self._frame_condition.notify_all()

    @staticmethod
    def _mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 2) if values else 0.0

    def _external_controls(self) -> dict[str, dict[str, Any]]:
        requested_resolution = None if not self._source_info else {
            "width": self._source_info.width, "height": self._source_info.height,
        }
        return {
            "resolution": {"mode": "read_only", "requested": requested_resolution, "actual": requested_resolution, "unit": "px"},
            "fps": {"mode": "read_only", "requested": self.settings.output_fps or None, "actual": round(self._actual_fps(), 2), "unit": "fps"},
            "exposure": {"mode": "unsupported", "requested": None, "actual": None, "unit": ""},
            "white_balance": {"mode": "unsupported", "requested": None, "actual": None, "unit": ""},
            "gain": {"mode": "unsupported", "requested": None, "actual": None, "unit": ""},
        }

    def status(self) -> dict[str, Any]:
        metadata = self.frame_metadata()
        if self.settings.kind == "local":
            state = self.local_service.status()
            if state.get("reconnecting"):
                source_state = "backoff"
            elif state.get("running") and state.get("frame_ready"):
                source_state = "streaming"
            elif state.get("running"):
                source_state = "connecting"
            else:
                source_state = "stopped"
            with self._state_lock:
                self.state = source_state
            return state | {
                "source": {
                    "kind": "local", "source_id": self.settings.source_id,
                    "generation": self.source_generation, "state": source_state,
                    "uri": "", "leases": list(self.leases),
                },
                "video_source_settings": self.settings.to_dict(),
                "freshness": metadata,
                "result_stale": metadata["stale"],
            }

        with self._state_lock:
            timestamps = list(self._timestamps)
            read_wait = list(self._read_wait_ms)
            source = self._source
            error = self.last_error
            state_name = self.state
            info = self._source_info
        intervals = [(b - a) * 1000.0 for a, b in zip(timestamps, timestamps[1:])]
        backend_status = {} if source is None else source.status()
        queue_drops = int(backend_status.get("queue_drops", 0))
        captures = self.captures
        return {
            "running": self.running,
            "active_backend": f"ffmpeg-{self.settings.kind}",
            "frame_ready": not metadata["stale"],
            "frame_count": self.frame_count,
            "actual_fps": round(self._actual_fps(), 2),
            "dropped_frames": self.estimated_drops,
            "read_failures": self.read_failures,
            "reconnect_count": self.reconnect_count,
            "reconnecting": state_name in {"connecting", "backoff"},
            "camera_error": error,
            "read_latency_ms": self._mean(read_wait),
            "max_latency_ms": round(max(read_wait), 2) if read_wait else 0.0,
            "frame_interval_ms": self._mean(intervals),
            "capture_count": len(captures),
            "captures": [path.name for path in captures],
            "settings": asdict(self.local_service.settings),
            "controls": self._external_controls(),
            "source": {
                "kind": self.settings.kind,
                "source_id": self.settings.source_id,
                "generation": self.source_generation,
                "state": state_name,
                "uri": self.settings.to_dict()["uri"],
                "leases": list(self.leases),
                "connected_seconds": None if self._connected_since is None else round(max(0.0, time.monotonic() - self._connected_since), 2),
                "info": None if info is None else {
                    "width": info.width, "height": info.height,
                    "fps": round(info.fps, 3), "codec": info.codec,
                },
            },
            "video_source_settings": self.settings.to_dict(),
            "freshness": metadata,
            "result_stale": metadata["stale"],
            "metrics": {
                "estimated_drops": self.estimated_drops,
                "queue_drops": queue_drops,
                "jitter_ms": round(float(np.std(intervals)), 2) if intervals else 0.0,
            },
        }

    def update_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        updated = self.local_service.update_settings(values)
        if self.settings.kind == "local" and self.local_service.running:
            with self._state_lock:
                self.source_generation += 1
        return updated

    def save_frame(self) -> dict[str, Any]:
        if self.settings.kind == "local":
            return self.local_service.save_frame()
        frame = self.latest_frame_copy()
        if frame is None or self.frame_metadata()["stale"]:
            raise RuntimeError("尚未获取到新鲜的视频帧")
        numbers = [
            int(match.group(1)) for path in self.captures
            if (match := CAPTURE_NAME.fullmatch(path.name)) is not None
        ]
        path = self.capture_dir / f"capture_{max(numbers, default=0) + 1:03d}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError("保存图片失败")
        return {"name": path.name, "count": len(self.captures)}

    def delete_capture(self, name: str) -> dict[str, Any]:
        return self.local_service.delete_capture(name)
