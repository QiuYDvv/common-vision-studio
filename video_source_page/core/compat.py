"""Compatibility helpers for consumers that also accept the legacy camera service."""

from __future__ import annotations

import time
from typing import Any

from .models import FramePacket


def acquire_video_source(service: Any, consumer_id: str) -> bool:
    """Acquire a shared source lease, or return whether a legacy camera was started."""
    acquire = getattr(service, "acquire", None)
    if callable(acquire):
        acquire(consumer_id)
        return False
    started = not bool(service.running)
    if started:
        service.start()
    return started


def release_video_source(
    service: Any,
    consumer_id: str,
    legacy_started: bool,
    *,
    release_legacy: bool = True,
) -> None:
    release = getattr(service, "release", None)
    if callable(release):
        release(consumer_id)
    elif legacy_started and release_legacy:
        service.stop()


def latest_frame_packet(service: Any) -> FramePacket | None:
    getter = getattr(service, "latest_frame_packet", None)
    if callable(getter):
        return getter()
    snapshot = service.latest_frame_snapshot()
    if snapshot is None:
        return None
    frame_id, timestamp, frame = snapshot
    return FramePacket(
        frame_id=int(frame_id), source_id="legacy-camera", source_generation=0,
        received_monotonic=float(timestamp),
        wall_timestamp=time.time() - max(0.0, time.monotonic() - float(timestamp)),
        image=frame,
    )


def wait_for_frame(
    service: Any, last_frame_id: int | None, timeout: float | None = 1.0,
) -> FramePacket | None:
    """Wait for a new frame while supporting both manager and legacy services."""
    waiter = getattr(service, "wait_for_frame", None)
    if callable(waiter):
        value = waiter(last_frame_id, timeout)
        if value is None or isinstance(value, FramePacket):
            return value
        frame_id, timestamp, frame = value
        return FramePacket(
            frame_id=int(frame_id), source_id="legacy-camera", source_generation=0,
            received_monotonic=float(timestamp),
            wall_timestamp=time.time() - max(0.0, time.monotonic() - float(timestamp)),
            image=frame,
        )

    deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
    while True:
        packet = latest_frame_packet(service)
        if packet is not None and (
            last_frame_id is None or packet.frame_id != last_frame_id
        ):
            return packet
        if deadline is not None and time.monotonic() >= deadline:
            return None
        time.sleep(0.01)


def freshness(packet: FramePacket | None, max_age_ms: float) -> dict[str, Any]:
    if packet is None:
        return {
            "source_id": None, "source_generation": None, "frame_id": None,
            "frame_age_ms": None, "max_age_ms": float(max_age_ms), "stale": True,
        }
    age = packet.age_ms(time.monotonic())
    return {
        "source_id": packet.source_id,
        "source_generation": packet.source_generation,
        "frame_id": packet.frame_id,
        "frame_age_ms": round(age, 2),
        "max_age_ms": float(max_age_ms),
        "stale": age > max_age_ms,
    }
