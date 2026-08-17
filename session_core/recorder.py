"""会话目录、SQLite 事件库和非阻塞媒体记录器。"""

from __future__ import annotations

import hashlib
import json
import queue
import re
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .events import EventBus, FrameEvent, ResultEvent, SerialEvent, SystemEvent, event_bus

SESSION_ID = re.compile(r"^[0-9A-Za-z_-]{1,96}$")
SAFE_NAME = re.compile(r"[^0-9A-Za-z_.-]+")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "value"):
        return value.value
    return str(value)


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=_json_default)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
    temporary.replace(path)


@dataclass(slots=True)
class RecordOptions:
    name: str = "现场会话"
    modules: tuple[str, ...] = ()
    record_source: bool = True
    record_processed: bool = True
    record_serial: bool = True
    video_codec: str = "MJPG"
    source_fps: float = 60.0
    processed_fps: float = 12.0
    jpeg_quality: int = 90
    notes: str = ""

    def validate(self) -> None:
        if not str(self.name).strip():
            raise ValueError("会话名称不能为空")
        if len(str(self.name)) > 120:
            raise ValueError("会话名称不能超过 120 个字符")
        if len(self.video_codec) != 4:
            raise ValueError("视频编码必须是四字符编码")
        if not 0 < float(self.source_fps) <= 240:
            raise ValueError("source_fps 必须位于 (0, 240]")
        if not 0 < float(self.processed_fps) <= 120:
            raise ValueError("processed_fps 必须位于 (0, 120]")
        if not 1 <= int(self.jpeg_quality) <= 100:
            raise ValueError("jpeg_quality 必须位于 [1, 100]")
        self.modules = tuple(sorted({str(value).strip() for value in self.modules if str(value).strip()}))


class SessionStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def session_path(self, session_id: str) -> Path:
        if not SESSION_ID.fullmatch(str(session_id)):
            raise ValueError("会话 ID 无效")
        path = (self.root / session_id).resolve()
        if path.parent != self.root:
            raise ValueError("会话路径越界")
        return path

    def create(self, name: str) -> tuple[str, Path]:
        prefix = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_id = f"{prefix}_{uuid.uuid4().hex[:10]}"
        path = self.session_path(session_id)
        path.mkdir(parents=False, exist_ok=False)
        (path / "media").mkdir()
        (path / "runs").mkdir()
        (path / "config").mkdir()
        return session_id, path

    def list_sessions(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for path in sorted(self.root.iterdir(), reverse=True):
            if not path.is_dir() or not SESSION_ID.fullmatch(path.name):
                continue
            manifest_path = path / "manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                manifest = {"session_id": path.name, "state": "damaged"}
            manifest["size_bytes"] = self._directory_size(path)
            manifest["incomplete"] = (path / "incomplete.marker").exists()
            result.append(manifest)
        return result

    def delete(self, session_id: str) -> dict[str, str]:
        """Delete one session after validating its ID and directory."""
        path = self.session_path(session_id)
        if not path.exists():
            raise ValueError("会话不存在")
        if not path.is_dir():
            raise ValueError("会话路径无效")
        shutil.rmtree(path)
        return {"deleted": str(session_id)}

    @staticmethod
    def _directory_size(path: Path) -> int:
        total = 0
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
        return total

    def disk_status(self) -> dict[str, int]:
        usage = shutil.disk_usage(self.root)
        return {"total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free}


class _VideoTrack:
    def __init__(self, media_dir: Path, name: str, codec: str, fps: float) -> None:
        self.media_dir = media_dir
        self.name = SAFE_NAME.sub("_", name).strip("._") or "stream"
        self.codec = codec
        self.fps = float(fps)
        self.writer: cv2.VideoWriter | None = None
        self.size: tuple[int, int] | None = None
        self.segment = 0
        self.frame_index = 0
        self.files: list[str] = []

    def _open(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        self.segment += 1
        suffix = "" if self.segment == 1 else f"_part{self.segment:02d}"
        filename = f"{self.name}{suffix}.avi"
        path = self.media_dir / filename
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*self.codec), self.fps, (width, height)
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"无法创建视频文件：{path.name}")
        self.writer = writer
        self.size = (width, height)
        self.frame_index = 0
        self.files.append(f"media/{filename}")

    def write(self, frame: np.ndarray) -> tuple[int, int]:
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("视频帧必须是灰度或 BGR 图像")
        size = (int(frame.shape[1]), int(frame.shape[0]))
        if self.writer is None or self.size != size:
            self.close_writer()
            self._open(frame)
        assert self.writer is not None
        self.writer.write(np.ascontiguousarray(frame))
        index = self.frame_index
        self.frame_index += 1
        return self.segment, index

    def close_writer(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def close(self) -> None:
        self.close_writer()

    def to_dict(self) -> dict[str, Any]:
        return {
            "codec": self.codec, "container": "avi", "fps": self.fps,
            "passthrough": False, "files": list(self.files),
        }


class _JpegTrack:
    """Write already-compressed algorithm previews without decoding or re-encoding."""

    def __init__(self, media_dir: Path, name: str, fps: float) -> None:
        self.media_dir = media_dir
        self.name = SAFE_NAME.sub("_", name).strip("._") or "processed"
        self.fps = float(fps)
        self.handle: Any | None = None
        self.frame_index = 0
        self.files: list[str] = []

    def _open(self) -> None:
        filename = f"{self.name}.mjpg"
        self.handle = (self.media_dir / filename).open("xb")
        self.files.append(f"media/{filename}")

    def write(self, jpeg: bytes) -> tuple[int, int]:
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise ValueError("算法预览不是有效的 JPEG 图像")
        if self.handle is None:
            self._open()
        assert self.handle is not None
        self.handle.write(jpeg)
        index = self.frame_index
        self.frame_index += 1
        return 1, index

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "codec": "MJPG", "container": "mjpeg", "fps": self.fps,
            "passthrough": True, "files": list(self.files),
        }


@dataclass(slots=True)
class _StoredFrame:
    event: FrameEvent
    media_track: str
    media_segment: int
    media_frame_index: int


@dataclass(slots=True)
class _StoredResult:
    event: ResultEvent
    media_track: str | None = None
    media_segment: int | None = None
    media_frame_index: int | None = None


class SessionRecorder:
    """订阅全局事件并异步写入会话；回调本身只执行非阻塞入队。"""

    def __init__(
        self,
        store: SessionStore,
        *,
        bus: EventBus = event_bus,
        snapshot_provider: Callable[[], dict[str, Any]] | None = None,
        frame_queue_size: int = 180,
        event_queue_size: int = 8192,
    ) -> None:
        self.store = store
        self.bus = bus
        self.snapshot_provider = snapshot_provider
        self.frame_queue_size = int(frame_queue_size)
        self.event_queue_size = int(event_queue_size)
        self._lock = threading.RLock()
        self._source_queue: queue.Queue[FrameEvent] | None = None
        self._processed_queue: queue.Queue[ResultEvent] | None = None
        self._aux_queue: queue.Queue[SerialEvent | SystemEvent] | None = None
        self._metadata_queue: queue.Queue[Any] | None = None
        self._stop_event = threading.Event()
        self._source_done = threading.Event()
        self._processed_done = threading.Event()
        self._writer_thread: threading.Thread | None = None
        self._source_writer_thread: threading.Thread | None = None
        self._processed_writer_thread: threading.Thread | None = None
        self._tokens: list[str] = []
        self._options: RecordOptions | None = None
        self._session_id: str | None = None
        self._session_path: Path | None = None
        self._started_monotonic_ns: int | None = None
        self._started_wall_time_ns: int | None = None
        self._stopped_wall_time_ns: int | None = None
        self._frames_written = 0
        self._results_written = 0
        self._serial_written = 0
        self._system_written = 0
        self._dropped_frames = 0
        self._dropped_events = 0
        self._sampled_out_frames = 0
        self._sampled_out_results = 0
        self._last_error: str | None = None
        self._tracks: dict[str, _VideoTrack | _JpegTrack] = {}
        self._last_source_sample_ns: dict[str, int] = {}
        self._last_result_sample_ns: dict[str, int] = {}
        self._initial_config_revision: str | None = None
        self._final_config_revision: str | None = None
        self._finalized = False

    @property
    def running(self) -> bool:
        return any(
            thread is not None and thread.is_alive()
            for thread in (
                self._writer_thread,
                self._source_writer_thread,
                self._processed_writer_thread,
            )
        )

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def start(self, options: RecordOptions | None = None) -> dict[str, Any]:
        with self._lock:
            if self.running:
                raise RuntimeError("已有会话正在录制")
            if self._tokens:
                raise RuntimeError("上一次录制异常中止，请先停止并完成会话收尾")
            options = options or RecordOptions()
            options.validate()
            session_id, session_path = self.store.create(options.name)
            self._options = options
            self._session_id = session_id
            self._session_path = session_path
            self._started_monotonic_ns = time.monotonic_ns()
            self._started_wall_time_ns = time.time_ns()
            self._stopped_wall_time_ns = None
            self._frames_written = self._results_written = self._serial_written = 0
            self._system_written = self._dropped_frames = self._dropped_events = 0
            self._sampled_out_frames = self._sampled_out_results = 0
            self._last_error = None
            self._tracks = {}
            self._last_source_sample_ns = {}
            self._last_result_sample_ns = {}
            self._initial_config_revision = None
            self._final_config_revision = None
            self._finalized = False
            self._source_queue = queue.Queue(maxsize=self.frame_queue_size)
            self._processed_queue = queue.Queue(maxsize=self.event_queue_size)
            self._aux_queue = queue.Queue(maxsize=self.event_queue_size)
            self._metadata_queue = queue.Queue()
            self._stop_event.clear()
            self._source_done.clear()
            self._processed_done.clear()

            try:
                snapshot: dict[str, Any] = {}
                if self.snapshot_provider is not None:
                    snapshot = self.snapshot_provider()
                self._initial_config_revision = snapshot.get("config_revision")
                _atomic_json(session_path / "config" / "snapshot.json", snapshot)
                (session_path / "incomplete.marker").write_text("recording\n", encoding="ascii")
                self._write_manifest("recording")
            except Exception as exc:
                self._last_error = str(exc)
                self._stopped_wall_time_ns = time.time_ns()
                (session_path / "incomplete.marker").write_text("snapshot_failed\n", encoding="ascii")
                self._write_manifest("failed")
                raise

            self._tokens = [
                self.bus.subscribe("frame", self._on_frame),
                self.bus.subscribe("result", self._on_event),
                self.bus.subscribe("serial", self._on_event),
                self.bus.subscribe("system", self._on_event),
            ]
            self._source_writer_thread = threading.Thread(
                target=self._source_writer_loop, name="session-source-writer", daemon=True,
            )
            self._processed_writer_thread = threading.Thread(
                target=self._processed_writer_loop, name="session-processed-writer", daemon=True,
            )
            self._writer_thread = threading.Thread(
                target=self._metadata_writer_loop, name="session-metadata-writer", daemon=True,
            )
            self._source_writer_thread.start()
            self._processed_writer_thread.start()
            self._writer_thread.start()
        return self.status()

    @staticmethod
    def _sample_due(
        schedule: dict[str, int], key: str, timestamp_ns: int, fps: float,
    ) -> bool:
        interval_ns = max(1, round(1_000_000_000 / fps))
        previous = schedule.get(key)
        if previous is not None and timestamp_ns >= previous and timestamp_ns - previous < interval_ns:
            return False
        schedule[key] = timestamp_ns
        return True

    def _put_latest(self, target: queue.Queue[Any], event: Any, counter: str) -> None:
        try:
            target.put_nowait(event)
            return
        except queue.Full:
            pass

        dropped = False
        try:
            target.get_nowait()
            dropped = True
        except queue.Empty:
            pass
        try:
            target.put_nowait(event)
        except queue.Full:
            dropped = True
        if dropped:
            with self._lock:
                setattr(self, counter, int(getattr(self, counter)) + 1)

    def _on_frame(self, event: FrameEvent) -> None:
        options, target = self._options, self._source_queue
        if options is None or target is None or not options.record_source:
            return
        with self._lock:
            if not self._sample_due(
                self._last_source_sample_ns,
                event.source_id,
                int(event.capture_monotonic_ns),
                options.source_fps,
            ):
                self._sampled_out_frames += 1
                return
        self._put_latest(target, event, "_dropped_frames")

    def _on_event(self, event: Any) -> None:
        options = self._options
        if options is None:
            return
        if isinstance(event, SerialEvent) and not options.record_serial:
            return
        if isinstance(event, ResultEvent) and options.modules and event.module not in options.modules:
            return
        if isinstance(event, ResultEvent):
            target = self._processed_queue
            if target is None:
                return
            with self._lock:
                if not self._sample_due(
                    self._last_result_sample_ns,
                    event.module,
                    int(event.capture_monotonic_ns),
                    options.processed_fps,
                ):
                    self._sampled_out_results += 1
                    return
            self._put_latest(target, event, "_dropped_events")
            return

        target = self._aux_queue
        if target is not None:
            self._put_latest(target, event, "_dropped_events")

    @staticmethod
    def _open_database(path: Path) -> sqlite3.Connection:
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY,
                source_id TEXT NOT NULL,
                frame_id INTEGER NOT NULL,
                capture_monotonic_ns INTEGER NOT NULL,
                capture_wall_time_ns INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                media_track TEXT,
                media_segment INTEGER,
                media_frame_index INTEGER,
                settings_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_frames_source_frame ON frames(source_id, frame_id);
            CREATE INDEX IF NOT EXISTS idx_frames_monotonic ON frames(capture_monotonic_ns);
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY,
                module TEXT NOT NULL,
                input_frame_id INTEGER NOT NULL,
                capture_monotonic_ns INTEGER NOT NULL,
                emitted_monotonic_ns INTEGER NOT NULL,
                emitted_wall_time_ns INTEGER NOT NULL,
                config_revision TEXT NOT NULL,
                processing_ms REAL,
                payload_json TEXT NOT NULL,
                media_track TEXT,
                media_segment INTEGER,
                media_frame_index INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_results_module_frame ON results(module, input_frame_id);
            CREATE TABLE IF NOT EXISTS serial_events (
                id INTEGER PRIMARY KEY,
                direction TEXT NOT NULL,
                monotonic_ns INTEGER NOT NULL,
                wall_time_ns INTEGER NOT NULL,
                port TEXT,
                data BLOB NOT NULL,
                decoded_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_serial_monotonic ON serial_events(monotonic_ns);
            CREATE TABLE IF NOT EXISTS system_events (
                id INTEGER PRIMARY KEY,
                category TEXT NOT NULL,
                message TEXT NOT NULL,
                monotonic_ns INTEGER NOT NULL,
                wall_time_ns INTEGER NOT NULL,
                details_json TEXT NOT NULL
            );
            """
        )
        return connection

    def _source_track(self) -> _VideoTrack:
        assert self._session_path is not None and self._options is not None
        with self._lock:
            track = self._tracks.get("source")
            if track is None:
                track = _VideoTrack(
                    self._session_path / "media", "source",
                    self._options.video_codec, self._options.source_fps,
                )
                self._tracks["source"] = track
        assert isinstance(track, _VideoTrack)
        return track

    def _processed_track(self, module: str) -> tuple[str, _JpegTrack]:
        assert self._session_path is not None and self._options is not None
        name = f"processed_{module}"
        with self._lock:
            track = self._tracks.get(name)
            if track is None:
                track = _JpegTrack(
                    self._session_path / "media", name, self._options.processed_fps,
                )
                self._tracks[name] = track
        assert isinstance(track, _JpegTrack)
        return name, track

    def _write_frame(self, connection: sqlite3.Connection, stored: _StoredFrame) -> None:
        event = stored.event
        height, width = event.image.shape[:2]
        connection.execute(
            """INSERT INTO frames (
                source_id, frame_id, capture_monotonic_ns, capture_wall_time_ns,
                width, height, media_track, media_segment, media_frame_index, settings_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.source_id,
                int(event.frame_id),
                int(event.capture_monotonic_ns),
                int(event.capture_wall_time_ns),
                int(width),
                int(height),
                stored.media_track,
                int(stored.media_segment),
                int(stored.media_frame_index),
                _json_dump(event.settings),
            ),
        )
        with self._lock:
            self._frames_written += 1

    def _write_result(self, connection: sqlite3.Connection, stored: _StoredResult) -> None:
        event = stored.event
        connection.execute(
            """INSERT INTO results (
                module, input_frame_id, capture_monotonic_ns, emitted_monotonic_ns,
                emitted_wall_time_ns, config_revision, processing_ms, payload_json,
                media_track, media_segment, media_frame_index
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.module,
                int(event.input_frame_id),
                int(event.capture_monotonic_ns),
                int(event.emitted_monotonic_ns),
                int(event.emitted_wall_time_ns),
                event.config_revision,
                None if event.processing_ms is None else float(event.processing_ms),
                _json_dump(event.payload),
                stored.media_track,
                stored.media_segment,
                stored.media_frame_index,
            ),
        )
        with self._lock:
            self._results_written += 1

    def _write_serial(self, connection: sqlite3.Connection, event: SerialEvent) -> None:
        connection.execute(
            """INSERT INTO serial_events (
                direction, monotonic_ns, wall_time_ns, port, data, decoded_json
            ) VALUES (?, ?, ?, ?, ?, ?)""",
            (
                event.direction,
                int(event.monotonic_ns),
                int(event.wall_time_ns),
                event.port,
                sqlite3.Binary(event.data),
                None if event.decoded is None else _json_dump(event.decoded),
            ),
        )
        with self._lock:
            self._serial_written += 1

    def _write_system(self, connection: sqlite3.Connection, event: SystemEvent) -> None:
        connection.execute(
            """INSERT INTO system_events (
                category, message, monotonic_ns, wall_time_ns, details_json
            ) VALUES (?, ?, ?, ?, ?)""",
            (
                event.category,
                event.message,
                int(event.monotonic_ns),
                int(event.wall_time_ns),
                _json_dump(event.details),
            ),
        )
        with self._lock:
            self._system_written += 1

    def _fail(self, exc: Exception) -> None:
        with self._lock:
            if self._last_error is None:
                self._last_error = str(exc)
        self._stop_event.set()

    def _enqueue_metadata(self, value: Any) -> bool:
        target = self._metadata_queue
        if target is None:
            return False
        while True:
            try:
                target.put(value, timeout=0.1)
                return True
            except queue.Full:
                with self._lock:
                    failed = self._last_error is not None
                if failed:
                    return False

    def _source_writer_loop(self) -> None:
        track: _VideoTrack | None = None
        try:
            while True:
                target = self._source_queue
                try:
                    event = None if target is None else target.get(timeout=0.05)
                except queue.Empty:
                    event = None
                if event is not None:
                    track = track or self._source_track()
                    segment, index = track.write(event.image)
                    self._enqueue_metadata(_StoredFrame(event, "source", segment, index))
                if self._stop_event.is_set() and (target is None or target.empty()):
                    break
        except Exception as exc:
            self._fail(exc)
        finally:
            if track is not None:
                track.close()
            self._source_done.set()

    def _processed_writer_loop(self) -> None:
        owned_tracks: dict[str, _JpegTrack] = {}
        try:
            while True:
                target = self._processed_queue
                try:
                    event = None if target is None else target.get(timeout=0.05)
                except queue.Empty:
                    event = None
                if event is not None:
                    stored = _StoredResult(event)
                    if self._options is not None and self._options.record_processed and event.preview_jpeg:
                        try:
                            name, track = self._processed_track(event.module)
                            owned_tracks[name] = track
                            segment, index = track.write(event.preview_jpeg)
                            stored.media_track = name
                            stored.media_segment = segment
                            stored.media_frame_index = index
                        except ValueError:
                            pass
                    self._enqueue_metadata(stored)
                if self._stop_event.is_set() and (target is None or target.empty()):
                    break
        except Exception as exc:
            self._fail(exc)
        finally:
            for track in owned_tracks.values():
                track.close()
            self._processed_done.set()

    def _metadata_writer_loop(self) -> None:
        assert self._session_path is not None
        connection: sqlite3.Connection | None = None
        pending = 0
        last_commit = time.monotonic()
        prefer_aux = False
        try:
            connection = self._open_database(self._session_path / "events.sqlite3")
            while True:
                metadata_queue = self._metadata_queue
                aux_queue = self._aux_queue
                event = None
                targets = (aux_queue, metadata_queue) if prefer_aux else (metadata_queue, aux_queue)
                for target in targets:
                    if target is None:
                        continue
                    try:
                        event = target.get_nowait()
                        break
                    except queue.Empty:
                        continue
                prefer_aux = not prefer_aux
                if isinstance(event, _StoredFrame):
                    self._write_frame(connection, event)
                    pending += 1
                elif isinstance(event, _StoredResult):
                    self._write_result(connection, event)
                    pending += 1
                elif isinstance(event, SerialEvent):
                    self._write_serial(connection, event)
                    pending += 1
                elif isinstance(event, SystemEvent):
                    self._write_system(connection, event)
                    pending += 1

                now = time.monotonic()
                if pending >= 200 or (pending and now - last_commit >= 0.5):
                    connection.commit()
                    pending = 0
                    last_commit = now

                if event is None:
                    time.sleep(0.01)

                media_done = self._source_done.is_set() and self._processed_done.is_set()
                queues_empty = (
                    (metadata_queue is None or metadata_queue.empty())
                    and (aux_queue is None or aux_queue.empty())
                )
                if self._stop_event.is_set() and media_done and queues_empty:
                    break
            connection.commit()
        except Exception as exc:
            self._fail(exc)
        finally:
            if connection is not None:
                connection.close()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._session_id is None or self._finalized:
                return self.status()
            for token in self._tokens:
                self.bus.unsubscribe(token)
            self._tokens.clear()
            self._stop_event.set()
            threads = tuple(
                thread for thread in (
                    self._source_writer_thread,
                    self._processed_writer_thread,
                    self._writer_thread,
                )
                if thread is not None
            )
        deadline = time.monotonic() + 20.0
        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
        with self._lock:
            if any(thread.is_alive() for thread in threads):
                self._last_error = self._last_error or "录像写入线程未在超时内结束"
                self._write_manifest("failed")
                return self.status()
            self._writer_thread = self._source_writer_thread = self._processed_writer_thread = None
            self._stopped_wall_time_ns = time.time_ns()
            if self.snapshot_provider is not None and not self._last_error:
                try:
                    final_snapshot = self.snapshot_provider()
                    self._final_config_revision = final_snapshot.get("config_revision")
                    assert self._session_path is not None
                    _atomic_json(self._session_path / "config" / "snapshot_end.json", final_snapshot)
                except Exception as exc:
                    self._last_error = f"最终配置快照失败：{exc}"
            state = "failed" if self._last_error else "complete"
            self._write_manifest(state)
            if self._session_path is not None and not self._last_error:
                (self._session_path / "incomplete.marker").unlink(missing_ok=True)
                self._write_checksums()
            self._finalized = True
            result = self.status()
        return result

    def _manifest(self, state: str) -> dict[str, Any]:
        options = None if self._options is None else asdict(self._options)
        elapsed = 0.0
        if self._started_monotonic_ns is not None:
            elapsed = max(0.0, (time.monotonic_ns() - self._started_monotonic_ns) / 1e9)
        return {
            "schema_version": 1,
            "session_id": self._session_id,
            "name": None if self._options is None else self._options.name,
            "state": state,
            "started_wall_time_ns": self._started_wall_time_ns,
            "stopped_wall_time_ns": self._stopped_wall_time_ns,
            "elapsed_seconds": round(elapsed, 3),
            "options": options,
            "counters": {
                "frames_written": self._frames_written,
                "results_written": self._results_written,
                "serial_events_written": self._serial_written,
                "system_events_written": self._system_written,
                "dropped_frames": self._dropped_frames,
                "dropped_events": self._dropped_events,
                "sampled_out_frames": self._sampled_out_frames,
                "sampled_out_results": self._sampled_out_results,
            },
            "media_tracks": {name: track.to_dict() for name, track in self._tracks.items()},
            "config": {
                "initial_revision": self._initial_config_revision,
                "final_revision": self._final_config_revision,
                "changed_during_recording": bool(
                    self._initial_config_revision
                    and self._final_config_revision
                    and self._initial_config_revision != self._final_config_revision
                ),
            },
            "last_error": self._last_error,
        }

    def _write_manifest(self, state: str) -> None:
        if self._session_path is not None:
            _atomic_json(self._session_path / "manifest.json", self._manifest(state))

    def _write_checksums(self) -> None:
        assert self._session_path is not None
        rows: list[str] = []
        for path in sorted(self._session_path.rglob("*")):
            if not path.is_file() or path.name in {"checksums.sha256", "incomplete.marker"}:
                continue
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            rows.append(f"{digest.hexdigest()}  {path.relative_to(self._session_path).as_posix()}")
        (self._session_path / "checksums.sha256").write_text(
            "\n".join(rows) + ("\n" if rows else ""), encoding="ascii"
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            source_depth = 0 if self._source_queue is None else self._source_queue.qsize()
            processed_depth = 0 if self._processed_queue is None else self._processed_queue.qsize()
            aux_depth = 0 if self._aux_queue is None else self._aux_queue.qsize()
            metadata_depth = 0 if self._metadata_queue is None else self._metadata_queue.qsize()
            state = "idle"
            if self._session_id is not None:
                state = "recording" if self.running else ("failed" if self._last_error else "stopped")
            return {
                "running": self.running,
                "state": state,
                "session_id": self._session_id,
                "session_path": None if self._session_path is None else str(self._session_path),
                "options": None if self._options is None else asdict(self._options),
                "frames_written": self._frames_written,
                "results_written": self._results_written,
                "serial_events_written": self._serial_written,
                "system_events_written": self._system_written,
                "dropped_frames": self._dropped_frames,
                "dropped_events": self._dropped_events,
                "sampled_out_frames": self._sampled_out_frames,
                "sampled_out_results": self._sampled_out_results,
                "frame_queue_depth": source_depth,
                "event_queue_depth": processed_depth + aux_depth + metadata_depth,
                "source_queue_depth": source_depth,
                "processed_queue_depth": processed_depth,
                "aux_queue_depth": aux_depth,
                "metadata_queue_depth": metadata_depth,
                "last_error": self._last_error,
                "disk": self.store.disk_status(),
            }
