"""进程内旁路事件总线和稳定的数据契约。"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

LOGGER = logging.getLogger(__name__)

EventCallback = Callable[[Any], None]


def config_revision(value: Mapping[str, Any] | None) -> str:
    """为配置生成可复现的短版本号。"""

    encoded = json.dumps(
        value or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(slots=True)
class FrameEvent:
    source_id: str
    frame_id: int
    capture_monotonic_ns: int
    capture_wall_time_ns: int
    image: Any
    settings: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ResultEvent:
    module: str
    input_frame_id: int
    capture_monotonic_ns: int
    emitted_monotonic_ns: int
    emitted_wall_time_ns: int
    config_revision: str
    payload: dict[str, Any]
    processing_ms: float | None = None
    preview_jpeg: bytes | None = None


@dataclass(frozen=True, slots=True)
class SerialEvent:
    direction: str
    monotonic_ns: int
    wall_time_ns: int
    data: bytes
    port: str | None = None
    decoded: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class SystemEvent:
    category: str
    message: str
    monotonic_ns: int = field(default_factory=time.monotonic_ns)
    wall_time_ns: int = field(default_factory=time.time_ns)
    details: dict[str, Any] = field(default_factory=dict)


class EventBus:
    """轻量同步分发器；订阅者必须快速返回并自行排队。"""

    KINDS = ("frame", "result", "serial", "system")

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, dict[str, EventCallback]] = {
            kind: {} for kind in self.KINDS
        }

    def subscribe(self, kind: str, callback: EventCallback) -> str:
        if kind not in self._subscribers:
            raise ValueError(f"未知事件类型：{kind}")
        if not callable(callback):
            raise TypeError("callback 必须可调用")
        token = uuid.uuid4().hex
        with self._lock:
            self._subscribers[kind][token] = callback
        return token

    def unsubscribe(self, token: str) -> None:
        with self._lock:
            for subscribers in self._subscribers.values():
                if token in subscribers:
                    del subscribers[token]
                    return

    def has_subscribers(self, kind: str) -> bool:
        with self._lock:
            return bool(self._subscribers.get(kind))

    def publish(self, kind: str, event: Any) -> int:
        with self._lock:
            callbacks = tuple(self._subscribers.get(kind, {}).values())
        delivered = 0
        for callback in callbacks:
            try:
                callback(event)
                delivered += 1
            except Exception:
                # 旁路观察器异常不能影响相机、算法或串口主链路。
                LOGGER.warning("event_subscriber_failed kind=%s", kind, exc_info=True)
                continue
        return delivered

    def subscriber_counts(self) -> dict[str, int]:
        with self._lock:
            return {kind: len(values) for kind, values in self._subscribers.items()}


event_bus = EventBus()
