"""识别后端调度、结果缓存和通用目标关联。"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np

from .contracts import BoundingBox, RecognitionBatch, RecognitionContext, TargetObservation
from .interfaces import BaseRecognizer


@dataclass(slots=True)
class _Entry:
    recognizer: BaseRecognizer
    enabled: bool = True
    interval: int = 1
    last_targets: tuple[TargetObservation, ...] = ()
    last_frame_id: int = -1
    last_error: str | None = None
    processed_frames: int = 0
    failed_frames: int = 0
    timings_ms: deque[float] = field(default_factory=lambda: deque(maxlen=120))


@dataclass(slots=True)
class _Track:
    target_id: str
    category: str
    bbox: BoundingBox
    last_frame_id: int
    velocity_px_per_frame: tuple[float, float] = (0.0, 0.0)


def _assignment(candidates: list[tuple[float, int, str]]) -> dict[int, str]:
    target_indices = sorted({target for _, target, _ in candidates})
    track_ids = sorted({track for _, _, track in candidates})
    if len(target_indices) > 14 or len(track_ids) > 14:
        selected: dict[int, str] = {}
        used: set[str] = set()
        for _, target, track in sorted(candidates):
            if target not in selected and track not in used:
                selected[target] = track
                used.add(track)
        return selected
    bit = {track: index for index, track in enumerate(track_ids)}
    per_target = {target: tuple(sorted((cost, track) for cost, item, track in candidates if item == target))
                  for target in target_indices}

    @lru_cache(maxsize=None)
    def solve(position: int, mask: int) -> tuple[int, float, tuple[tuple[int, str], ...]]:
        if position >= len(target_indices):
            return 0, 0.0, ()
        target = target_indices[position]
        best = solve(position + 1, mask)
        for cost, track in per_target[target]:
            track_bit = 1 << bit[track]
            if mask & track_bit:
                continue
            count, total, rows = solve(position + 1, mask | track_bit)
            candidate = count + 1, total + cost, ((target, track),) + rows
            if candidate[0] > best[0] or (candidate[0] == best[0] and candidate[1] < best[1]):
                best = candidate
        return best

    return dict(solve(0, 0)[2])


class RecognitionEngine:
    """Run registered recognizers without allowing one backend to break the frame."""

    def __init__(self, *, track_max_age_frames: int = 12, track_iou_threshold: float = 0.20,
                 cache_confidence_decay: float = 0.96) -> None:
        self._entries: dict[str, _Entry] = {}
        self._tracks: dict[str, _Track] = {}
        self._next_track_id = 1
        self._track_max_age_frames = max(1, int(track_max_age_frames))
        self._track_iou_threshold = float(track_iou_threshold)
        self._cache_confidence_decay = float(cache_confidence_decay)
        if not 0 < self._cache_confidence_decay <= 1:
            raise ValueError("cache_confidence_decay 必须在 (0, 1] 内")
        self._lock = threading.RLock()

    def register(self, recognizer: BaseRecognizer, *, enabled: bool = True, interval: int = 1) -> None:
        name = str(recognizer.name).strip()
        if not name:
            raise ValueError("识别器名称不能为空")
        if int(interval) <= 0:
            raise ValueError("识别周期必须大于 0")
        with self._lock:
            if name in self._entries:
                raise ValueError(f"识别器已经注册：{name}")
            self._entries[name] = _Entry(recognizer, bool(enabled), int(interval))

    def configure(self, values: dict[str, dict[str, Any]]) -> dict[str, Any]:
        with self._lock:
            for name, config in values.items():
                if name not in self._entries:
                    raise ValueError(f"未知识别器：{name}")
                entry = self._entries[name]
                if "interval" in config:
                    interval = int(config["interval"])
                    if interval <= 0 or interval > 120:
                        raise ValueError(f"{name} 的识别周期必须位于 [1, 120]")
                    entry.interval = interval
                if "enabled" in config:
                    entry.enabled = bool(config["enabled"])
                    if not entry.enabled:
                        entry.last_targets = ()
            return self.status()

    @staticmethod
    def _percentile(values: deque[float], percentile: float) -> float:
        if not values:
            return 0.0
        return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))

    def capabilities(self) -> dict[str, Any]:
        with self._lock:
            return {
                name: {
                    "capabilities": entry.recognizer.capabilities.to_dict(),
                    "health": entry.recognizer.health(),
                }
                for name, entry in self._entries.items()
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                name: {
                    "enabled": entry.enabled,
                    "interval": entry.interval,
                    "last_error": entry.last_error,
                    "processed_frames": entry.processed_frames,
                    "failed_frames": entry.failed_frames,
                    "last_target_count": len(entry.last_targets),
                    "latency_ms": {
                        "mean": round(sum(entry.timings_ms) / len(entry.timings_ms), 3) if entry.timings_ms else 0.0,
                        "p50": round(self._percentile(entry.timings_ms, 50), 3),
                        "p95": round(self._percentile(entry.timings_ms, 95), 3),
                    },
                    "health": entry.recognizer.health(),
                }
                for name, entry in self._entries.items()
            }

    @staticmethod
    def _stable_backend_id(target: TargetObservation) -> str | None:
        marker_id = target.attributes.get("marker_id")
        dictionary = target.attributes.get("dictionary")
        if marker_id is not None and dictionary:
            return f"{target.recognizer}:{dictionary}:{marker_id}"
        payload = target.attributes.get("payload")
        if target.category == "qr" and payload:
            import hashlib

            digest = hashlib.sha256(str(payload).encode("utf-8")).hexdigest()[:10]
            return f"qr:{digest}"
        return None

    def _assign_tracks(self, targets: list[TargetObservation], frame_id: int) -> list[TargetObservation]:
        expired = [key for key, track in self._tracks.items() if frame_id - track.last_frame_id > self._track_max_age_frames]
        for key in expired:
            del self._tracks[key]

        used: set[str] = set()
        assigned: list[TargetObservation] = []
        unstable: list[TargetObservation] = []
        for target in sorted(targets, key=lambda item: item.confidence, reverse=True):
            stable_id = self._stable_backend_id(target)
            if stable_id is not None:
                assigned_target = target.with_target_id(stable_id)
                self._update_track(stable_id, target.category, target.bbox, frame_id)
                assigned.append(assigned_target)
                used.add(stable_id)
                continue
            unstable.append(target)

        candidates: list[tuple[float, int, str]] = []
        for index, target in enumerate(unstable):
            for target_id, track in self._tracks.items():
                if target_id in used or track.category != target.category:
                    continue
                predicted = self._predicted_bbox(track, frame_id)
                overlap = predicted.intersection_over_union(target.bbox)
                distance = math.hypot(predicted.center.x - target.center.x, predicted.center.y - target.center.y)
                scale = max(1.0, math.hypot(predicted.width, predicted.height))
                distance_ratio = distance / scale
                size_change = abs(target.bbox.area / max(predicted.area, 1e-9) - 1.0)
                if overlap >= self._track_iou_threshold or (distance_ratio <= 0.75 and size_change <= 0.65):
                    candidates.append((0.70 * (1.0 - overlap) + 0.30 * min(1.0, distance_ratio), index, target_id))
        matches = _assignment(candidates)
        for index, target in enumerate(unstable):
            target_id = matches.get(index)
            if target_id is None:
                target_id = f"track-{self._next_track_id}"
                self._next_track_id += 1
            self._update_track(target_id, target.category, target.bbox, frame_id)
            used.add(target_id)
            assigned.append(target.with_target_id(target_id))
        return assigned

    @staticmethod
    def _predicted_bbox(track: _Track, frame_id: int) -> BoundingBox:
        frames = max(1, frame_id - track.last_frame_id)
        dx, dy = track.velocity_px_per_frame[0] * frames, track.velocity_px_per_frame[1] * frames
        return BoundingBox(track.bbox.x_min + dx, track.bbox.y_min + dy,
                           track.bbox.x_max + dx, track.bbox.y_max + dy)

    def _update_track(self, target_id: str, category: str, bbox: BoundingBox, frame_id: int) -> None:
        previous = self._tracks.get(target_id)
        velocity = (0.0, 0.0)
        if previous is not None and frame_id > previous.last_frame_id:
            frames = frame_id - previous.last_frame_id
            measured = ((bbox.center.x - previous.bbox.center.x) / frames,
                        (bbox.center.y - previous.bbox.center.y) / frames)
            velocity = (0.55 * measured[0] + 0.45 * previous.velocity_px_per_frame[0],
                        0.55 * measured[1] + 0.45 * previous.velocity_px_per_frame[1])
        self._tracks[target_id] = _Track(target_id, category, bbox, frame_id, velocity)

    def process(self, frame: np.ndarray, context: RecognitionContext) -> RecognitionBatch:
        if frame is None or frame.ndim not in (2, 3) or frame.size == 0:
            raise ValueError("输入图像无效")
        started = time.perf_counter()
        fresh_by_name: dict[str, list[TargetObservation]] = {}
        cached: list[TargetObservation] = []
        with self._lock:
            entries = list(self._entries.items())
        for name, entry in entries:
            if not entry.enabled:
                continue
            should_run = entry.last_frame_id < 0 or context.frame_id % entry.interval == 0
            if not should_run:
                age = max(0, context.frame_id - entry.last_frame_id)
                confidence_scale = self._cache_confidence_decay ** age
                cached.extend(replace(
                    target,
                    confidence=float(np.clip(target.confidence * confidence_scale, 0.0, 1.0)),
                    attributes={**target.attributes, "cached": True, "age_frames": age},
                ) for target in entry.last_targets)
                continue
            backend_started = time.perf_counter()
            try:
                values = entry.recognizer.recognize(frame, context)
                if any(target.recognizer != name for target in values):
                    raise ValueError(f"{name} 返回了错误的 recognizer 字段")
                error = None
            except Exception as exc:
                values = []
                error = str(exc)
            elapsed_ms = (time.perf_counter() - backend_started) * 1000.0
            with self._lock:
                entry.timings_ms.append(elapsed_ms)
                entry.last_frame_id = context.frame_id
                entry.last_error = error
                if error is None:
                    entry.processed_frames += 1
                    fresh_by_name[name] = values
                else:
                    entry.failed_frames += 1

        fresh = [target for values in fresh_by_name.values() for target in values]
        with self._lock:
            tracked_fresh = self._assign_tracks(fresh, context.frame_id)
            tracked_by_name: dict[str, list[TargetObservation]] = {}
            for target in tracked_fresh:
                tracked_by_name.setdefault(target.recognizer, []).append(target)
            for name, values in fresh_by_name.items():
                self._entries[name].last_targets = tuple(tracked_by_name.get(name, ()))
            targets = cached + tracked_fresh
        targets.sort(key=lambda item: item.confidence, reverse=True)
        return RecognitionBatch(
            frame_id=context.frame_id,
            timestamp=context.timestamp,
            targets=tuple(targets),
            processing_ms=(time.perf_counter() - started) * 1000.0,
        )

    def reset_tracking(self) -> None:
        """Drop cross-frame IDs when the physical video source changes."""
        with self._lock:
            self._tracks.clear()
            self._next_track_id = 1
            for entry in self._entries.values():
                entry.last_frame_id = -1
                entry.last_targets = ()

    def close(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
        for entry in entries:
            entry.recognizer.close()
