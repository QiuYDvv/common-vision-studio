"""从会话源视频逐帧重跑算法并保存不可变运行结果。"""

from __future__ import annotations

import json
import mmap
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from .recorder import SessionStore
from .scoring import compare_summaries, summarize_run


@dataclass(frozen=True, slots=True)
class ReplayFrame:
    frame_id: int
    capture_monotonic_ns: int
    capture_wall_time_ns: int
    image: np.ndarray


class FrameProcessor(Protocol):
    def process(self, frame: ReplayFrame) -> dict[str, Any]: ...

    def close(self) -> None: ...


class SessionReader:
    def __init__(self, store: SessionStore, session_id: str) -> None:
        self.store = store
        self.session_id = session_id
        self.path = store.session_path(session_id)
        if not self.path.is_dir():
            raise ValueError("会话不存在")
        try:
            self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("会话清单损坏") from exc
        self.database_path = self.path / "events.sqlite3"
        if not self.database_path.is_file():
            raise ValueError("会话事件库不存在")

    def frames(self) -> Iterator[ReplayFrame]:
        track = self.manifest.get("media_tracks", {}).get("source", {})
        files = track.get("files", [])
        if not files:
            return
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        capture: cv2.VideoCapture | None = None
        current_segment = 0
        current_index = -1
        try:
            rows = connection.execute(
                """SELECT frame_id, capture_monotonic_ns, capture_wall_time_ns,
                          media_segment, media_frame_index
                   FROM frames WHERE media_track = 'source' ORDER BY id"""
            )
            for row in rows:
                segment = int(row["media_segment"])
                target_index = int(row["media_frame_index"])
                if capture is None or segment != current_segment:
                    if capture is not None:
                        capture.release()
                    if segment < 1 or segment > len(files):
                        raise ValueError("源视频分段索引无效")
                    media = (self.path / files[segment - 1]).resolve()
                    if self.path not in media.parents:
                        raise ValueError("源视频路径越界")
                    capture = cv2.VideoCapture(str(media))
                    if not capture.isOpened():
                        raise RuntimeError(f"无法打开源视频：{media.name}")
                    current_segment = segment
                    current_index = -1
                image = None
                while current_index < target_index:
                    assert capture is not None
                    ok, candidate = capture.read()
                    if not ok:
                        raise RuntimeError("源视频提前结束")
                    current_index += 1
                    image = candidate
                if image is None:
                    assert capture is not None
                    capture.set(cv2.CAP_PROP_POS_FRAMES, target_index)
                    ok, image = capture.read()
                    if not ok:
                        raise RuntimeError("无法读取源视频帧")
                    current_index = target_index
                yield ReplayFrame(
                    int(row["frame_id"]),
                    int(row["capture_monotonic_ns"]),
                    int(row["capture_wall_time_ns"]),
                    image,
                )
        finally:
            if capture is not None:
                capture.release()
            connection.close()

    def serial_events(self) -> list[dict[str, Any]]:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        try:
            return [
                {
                    "direction": row["direction"],
                    "monotonic_ns": row["monotonic_ns"],
                    "wall_time_ns": row["wall_time_ns"],
                    "port": row["port"],
                    "data_hex": bytes(row["data"]).hex(),
                    "decoded": None if row["decoded_json"] is None else json.loads(row["decoded_json"]),
                }
                for row in connection.execute("SELECT * FROM serial_events ORDER BY monotonic_ns, id")
            ]
        finally:
            connection.close()

    def playback_info(self) -> dict[str, Any]:
        """Return seekable media tracks and their capture-time ranges."""
        tracks = self.manifest.get("media_tracks", {})
        connection = sqlite3.connect(self.database_path)
        try:
            values: list[dict[str, Any]] = []
            for name, track in tracks.items():
                if name == "source":
                    count, first_ns, last_ns = connection.execute(
                        """SELECT COUNT(*), MIN(capture_monotonic_ns), MAX(capture_monotonic_ns)
                           FROM frames WHERE media_track = 'source'"""
                    ).fetchone()
                else:
                    count, first_ns, last_ns = connection.execute(
                        """SELECT COUNT(*), MIN(capture_monotonic_ns), MAX(capture_monotonic_ns)
                           FROM results WHERE media_track = ?""",
                        (name,),
                    ).fetchone()
                if not count:
                    continue
                values.append({
                    "id": name,
                    "label": "原始画面" if name == "source" else name.removeprefix("processed_"),
                    "kind": "source" if name == "source" else "processed",
                    "fps": float(track.get("fps", 0.0)),
                    "count": int(count),
                    "first_ns": int(first_ns),
                    "last_ns": int(last_ns),
                    "files": list(track.get("files", [])),
                })
        finally:
            connection.close()

        values.sort(key=lambda item: (item["kind"] != "source", item["label"]))
        first_ns = min((item["first_ns"] for item in values), default=None)
        last_ns = max((item["last_ns"] for item in values), default=None)
        duration = 0.0 if first_ns is None or last_ns is None else max(0.0, (last_ns - first_ns) / 1_000_000_000)
        return {
            "session_id": self.session_id,
            "state": self.manifest.get("state"),
            "start_ns": first_ns,
            "end_ns": last_ns,
            "duration_seconds": round(duration, 6),
            "tracks": values,
        }

    @staticmethod
    def _safe_media_path(root: Path, relative: str) -> Path:
        path = (root / relative).resolve()
        if root not in path.parents:
            raise ValueError("媒体路径越界")
        if not path.is_file():
            raise ValueError(f"媒体文件不存在：{path.name}")
        return path

    def _count_before(
        self,
        table: str,
        condition: str,
        params: list[Any] | tuple[Any, ...],
        row_id: int,
    ) -> int:
        queries = {
            ("frames", "media_track = 'source'"): (
                "SELECT COUNT(*) FROM frames WHERE media_track = 'source' AND id <= ?"
            ),
            ("frames", "media_track = 'source' AND frame_id = ?"): (
                "SELECT COUNT(*) FROM frames WHERE media_track = 'source' AND frame_id = ? AND id <= ?"
            ),
            ("results", "media_track = ?"): (
                "SELECT COUNT(*) FROM results WHERE media_track = ? AND id <= ?"
            ),
            ("results", "media_track = ? AND input_frame_id = ?"): (
                "SELECT COUNT(*) FROM results WHERE media_track = ? AND input_frame_id = ? AND id <= ?"
            ),
        }
        query = queries.get((table, condition))
        if query is None:
            raise ValueError("不支持的媒体查询条件")
        connection = sqlite3.connect(self.database_path)
        try:
            return int(connection.execute(query, (*params, row_id)).fetchone()[0]) - 1
        finally:
            connection.close()

    def _find_track_row(
        self,
        table: str,
        condition: str,
        params: list[Any] | tuple[Any, ...],
        order: str,
        *,
        limit: int = 1,
        offset: int = 0,
    ) -> sqlite3.Row | None:
        queries = {
            ("frames", "media_track = 'source' AND frame_id = ?", "id DESC"): (
                "SELECT * FROM frames WHERE media_track = 'source' AND frame_id = ? ORDER BY id DESC LIMIT ? OFFSET ?"
            ),
            ("results", "media_track = ? AND input_frame_id = ?", "id DESC"): (
                "SELECT * FROM results WHERE media_track = ? AND input_frame_id = ? ORDER BY id DESC LIMIT ? OFFSET ?"
            ),
            ("frames", "media_track = 'source'", "ABS(capture_monotonic_ns - ?) ASC, id ASC"): (
                "SELECT * FROM frames WHERE media_track = 'source' ORDER BY ABS(capture_monotonic_ns - ?) ASC, id ASC LIMIT ? OFFSET ?"
            ),
            ("results", "media_track = ?", "ABS(capture_monotonic_ns - ?) ASC, id ASC"): (
                "SELECT * FROM results WHERE media_track = ? ORDER BY ABS(capture_monotonic_ns - ?) ASC, id ASC LIMIT ? OFFSET ?"
            ),
            ("frames", "media_track = 'source'", "id ASC"): (
                "SELECT * FROM frames WHERE media_track = 'source' ORDER BY id ASC LIMIT ? OFFSET ?"
            ),
            ("results", "media_track = ?", "id ASC"): (
                "SELECT * FROM results WHERE media_track = ? ORDER BY id ASC LIMIT ? OFFSET ?"
            ),
        }
        query = queries.get((table, condition, order))
        if query is None:
            raise ValueError("不支持的媒体查询条件")
        if limit < 1 or limit > 1000 or offset < 0:
            raise ValueError("媒体查询范围无效")
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute(query, (*params, limit, offset)).fetchone()
        finally:
            connection.close()

    def _get_track_row(
        self,
        track: str,
        *,
        index: int | None = None,
        frame_id: int | None = None,
        at_ns: int | None = None,
    ) -> tuple[sqlite3.Row, int]:
        if track not in self.manifest.get("media_tracks", {}):
            raise ValueError("媒体轨道不存在")
        if index is not None and index < 0:
            raise ValueError("媒体帧索引不能小于 0")
        table = "frames" if track == "source" else "results"
        condition = "media_track = 'source'" if track == "source" else "media_track = ?"
        params: list[Any] = [] if track == "source" else [track]
        if frame_id is not None:
            condition += " AND frame_id = ?" if track == "source" else " AND input_frame_id = ?"
            params.append(int(frame_id))
            order = "id DESC"
            row = self._find_track_row(table, condition, params, order)
        elif at_ns is not None:
            row = self._find_track_row(
                table, condition, params + [int(at_ns)],
                "ABS(capture_monotonic_ns - ?) ASC, id ASC",
            )
        else:
            row = self._find_track_row(table, condition, params, "id ASC", offset=int(index or 0))
        if row is None:
            raise ValueError("找不到对应媒体帧")
        sequence = self._count_before(table, condition, params, int(row["id"]))
        return row, sequence

    @staticmethod
    def _read_mjpeg(path: Path, index: int) -> bytes:
        if path.stat().st_size <= 0:
            raise ValueError("MJPEG 轨道为空")
        with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            offset = 0
            for _ in range(index + 1):
                start = mapped.find(b"\xff\xd8", offset)
                if start < 0:
                    raise ValueError("MJPEG 帧索引超出范围")
                end = mapped.find(b"\xff\xd9", start + 2)
                if end < 0:
                    raise ValueError("MJPEG 帧损坏")
                offset = end + 2
            return bytes(mapped[start:end + 2])

    def read_track_frame(
        self,
        track: str = "source",
        *,
        index: int | None = None,
        frame_id: int | None = None,
        at_ns: int | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        if sum(value is not None for value in (index, frame_id, at_ns)) > 1:
            raise ValueError("只能指定一种定位方式")
        row, sequence = self._get_track_row(track, index=index, frame_id=frame_id, at_ns=at_ns)
        track_info = self.manifest["media_tracks"][track]
        segment = int(row["media_segment"] or 1)
        files = track_info.get("files", [])
        if segment < 1 or segment > len(files):
            raise ValueError("媒体分段索引无效")
        media_path = self._safe_media_path(self.path, files[segment - 1])
        media_index = int(row["media_frame_index"] or 0)
        is_video_file = track == "source" or str(track_info.get("container", "")).lower() == "avi" or media_path.suffix.lower() == ".avi"
        if is_video_file:
            capture = cv2.VideoCapture(str(media_path))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES, media_index)
                ok, image = capture.read()
            finally:
                capture.release()
            if not ok or image is None:
                raise ValueError("无法读取原始视频帧")
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                raise ValueError("原始视频帧编码失败")
            payload = encoded.tobytes()
        else:
            payload = self._read_mjpeg(media_path, media_index)
        return payload, {
            "track": track,
            "index": sequence,
            "frame_id": int(row["frame_id"] if track == "source" else row["input_frame_id"]),
            "capture_monotonic_ns": int(row["capture_monotonic_ns"]),
            "media_segment": segment,
            "media_frame_index": media_index,
        }


class ReplayRunner:
    def __init__(self, store: SessionStore) -> None:
        self.store = store

    def run(
        self,
        session_id: str,
        module: str,
        processor: FrameProcessor,
        *,
        config_snapshot: dict[str, Any],
        max_frames: int | None = None,
        progress: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        reader = SessionReader(self.store, session_id)
        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{module}_{uuid.uuid4().hex[:8]}"
        run_path = reader.path / "runs" / run_id
        run_path.mkdir(parents=True)
        rows: list[dict[str, Any]] = []
        output = run_path / "results.jsonl"
        started = time.perf_counter()
        try:
            with output.open("w", encoding="utf-8") as handle:
                for index, frame in enumerate(reader.frames()):
                    if max_frames is not None and index >= max_frames:
                        break
                    frame_started = time.perf_counter()
                    try:
                        payload = processor.process(frame)
                        error = None
                    except Exception as exc:
                        payload = {}
                        error = str(exc)
                    processing_ms = (time.perf_counter() - frame_started) * 1000.0
                    row = {
                        "frame_id": frame.frame_id,
                        "capture_monotonic_ns": frame.capture_monotonic_ns,
                        "processing_ms": round(processing_ms, 6),
                        "payload": payload,
                        "error": error,
                    }
                    rows.append(row)
                    handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                    if progress is not None and (index + 1) % 10 == 0:
                        progress(index + 1)
                if progress is not None:
                    progress(len(rows))
        finally:
            processor.close()
        summary = summarize_run(module, rows)
        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "session_id": session_id,
            "module": module,
            "created_wall_time_ns": time.time_ns(),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "config_snapshot": config_snapshot,
            "summary": summary,
        }
        (run_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        return manifest

    def list_runs(self, session_id: str) -> list[dict[str, Any]]:
        reader = SessionReader(self.store, session_id)
        rows = []
        for path in sorted((reader.path / "runs").glob("*/manifest.json"), reverse=True):
            try:
                rows.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return rows

    def compare(self, session_id: str, run_a: str, run_b: str) -> dict[str, Any]:
        reader = SessionReader(self.store, session_id)

        def load(run_id: str) -> dict[str, Any]:
            if not re_full_run_id(run_id):
                raise ValueError("运行 ID 无效")
            path = reader.path / "runs" / run_id / "manifest.json"
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError as exc:
                raise ValueError("运行结果不存在") from exc

        first, second = load(run_a), load(run_b)
        if first.get("module") != second.get("module"):
            raise ValueError("只能比较同一算法模块")
        report = compare_summaries(first["summary"], second["summary"])
        report["a_run_id"] = str(first.get("run_id") or run_a)
        report["b_run_id"] = str(second.get("run_id") or run_b)
        return report


def re_full_run_id(value: str) -> bool:
    return bool(value) and len(value) <= 128 and all(character.isalnum() or character in "_-" for character in value)
