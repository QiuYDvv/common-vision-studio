from __future__ import annotations

import io
import json
import queue
import sqlite3
import time
import zipfile

import cv2
import numpy as np
import pytest

from session_core.config import ConfigComponent, ConfigRegistry, PresetStore
from session_core.events import EventBus, FrameEvent, ResultEvent, SerialEvent, SystemEvent
from session_core.recorder import RecordOptions, SessionRecorder, SessionStore
from session_core.replay import ReplayFrame, ReplayRunner, SessionReader


def _preview(frame: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    return encoded.tobytes()


def test_record_read_replay_and_compare(tmp_path) -> None:
    bus = EventBus()
    store = SessionStore(tmp_path / "sessions")
    recorder = SessionRecorder(
        store,
        bus=bus,
        snapshot_provider=lambda: {"schema_version": 1, "components": {"ball_tracking": {}}},
    )
    started = recorder.start(RecordOptions(
        name="field-test",
        modules=("ball_tracking",),
        source_fps=20.0,
        processed_fps=10.0,
    ))
    session_id = started["session_id"]

    base_mono = time.monotonic_ns()
    base_wall = time.time_ns()
    for frame_id in range(1, 7):
        frame = np.full((48, 64, 3), frame_id * 20, dtype=np.uint8)
        capture_ns = base_mono + frame_id * 50_000_000
        bus.publish("frame", FrameEvent(
            source_id="synthetic",
            frame_id=frame_id,
            capture_monotonic_ns=capture_ns,
            capture_wall_time_ns=base_wall + frame_id * 50_000_000,
            image=frame,
            settings={"width": 64, "height": 48},
        ))
        bus.publish("result", ResultEvent(
            module="ball_tracking",
            input_frame_id=frame_id,
            capture_monotonic_ns=capture_ns,
            emitted_monotonic_ns=capture_ns + 2_000_000,
            emitted_wall_time_ns=base_wall + frame_id * 50_000_000 + 2_000_000,
            config_revision="test-revision",
            payload={"count": 1, "balls": [{"center_px": [frame_id, 10]}]},
            processing_ms=2.0,
            preview_jpeg=_preview(frame),
        ))
    bus.publish("serial", SerialEvent("rx", base_mono, base_wall, b"\xaa\x55", "/dev/test"))
    bus.publish("system", SystemEvent("test", "ready"))

    stopped = recorder.stop()
    assert stopped["last_error"] is None
    assert stopped["frames_written"] == 6
    assert stopped["results_written"] == 3
    assert stopped["sampled_out_results"] == 3
    assert stopped["serial_events_written"] == 1

    session_path = store.session_path(session_id)
    manifest = json.loads((session_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["state"] == "complete"
    assert not (session_path / "incomplete.marker").exists()
    assert (session_path / "checksums.sha256").is_file()
    assert (session_path / "config" / "snapshot_end.json").is_file()
    reader = SessionReader(store, session_id)
    assert len(list(reader.frames())) == 6
    playback = reader.playback_info()
    assert playback["duration_seconds"] > 0
    assert {track["id"] for track in playback["tracks"]} == {"source", "processed_ball_tracking"}
    source_jpeg, source_meta = reader.read_track_frame("source", index=2)
    processed_jpeg, processed_meta = reader.read_track_frame("processed_ball_tracking", index=1)
    assert source_jpeg.startswith(b"\xff\xd8") and source_meta["index"] == 2
    assert processed_jpeg.startswith(b"\xff\xd8") and processed_meta["index"] == 1
    _, by_frame_meta = reader.read_track_frame("source", frame_id=4)
    assert by_frame_meta["frame_id"] == 4
    processed_track = manifest["media_tracks"]["processed_ball_tracking"]
    assert processed_track["container"] == "mjpeg"
    assert processed_track["passthrough"] is True
    assert (session_path / processed_track["files"][0]).is_file()

    class Processor:
        def __init__(self, shift: int) -> None:
            self.shift = shift
            self.closed = False

        def process(self, frame: ReplayFrame) -> dict:
            return {"count": 1, "balls": [{"center_px": [frame.frame_id + self.shift, 10]}]}

        def close(self) -> None:
            self.closed = True

    runner = ReplayRunner(store)
    first_processor = Processor(0)
    second_processor = Processor(2)
    first = runner.run(session_id, "ball_tracking", first_processor, config_snapshot={}, max_frames=4)
    second = runner.run(session_id, "ball_tracking", second_processor, config_snapshot={}, max_frames=4)
    assert first_processor.closed and second_processor.closed
    assert first["summary"]["total_frames"] == 4
    comparison = runner.compare(session_id, first["run_id"], second["run_id"])
    assert comparison["module"] == "ball_tracking"
    assert comparison["a_run_id"] == first["run_id"]
    assert comparison["b_run_id"] == second["run_id"]
    assert "timing_p95_ms" in comparison["delta"]

    connection = sqlite3.connect(session_path / "events.sqlite3")
    try:
        assert connection.execute("SELECT COUNT(*) FROM serial_events").fetchone()[0] == 1
    finally:
        connection.close()


def test_record_queue_overload_discards_oldest_item(tmp_path) -> None:
    recorder = SessionRecorder(SessionStore(tmp_path / "sessions"))
    target = queue.Queue(maxsize=2)

    recorder._put_latest(target, "oldest", "_dropped_events")
    recorder._put_latest(target, "middle", "_dropped_events")
    recorder._put_latest(target, "latest", "_dropped_events")

    assert [target.get_nowait(), target.get_nowait()] == ["middle", "latest"]
    assert recorder.status()["dropped_events"] == 1


def test_preset_bundle_round_trip_and_apply(tmp_path) -> None:
    state = {"threshold": 3}
    registry = ConfigRegistry()

    def validate(value: dict) -> None:
        if not 0 <= int(value["threshold"]) <= 10:
            raise ValueError("threshold out of range")

    def apply(value: dict) -> None:
        state.clear()
        state.update(value)

    registry.register(ConfigComponent("demo", lambda: dict(state), validate, apply))
    asset = tmp_path / "active" / "model.bin"
    asset.parent.mkdir()
    asset.write_bytes(b"model-v1")
    registry.register_asset("demo_model", asset, optional=False)

    store = PresetStore(tmp_path / "presets", registry)
    saved = store.save("task-a", full=True)
    exported = store.export_bundle(saved["preset_id"])
    imported = store.import_bundle(exported)

    state["threshold"] = 9
    asset.write_bytes(b"changed")
    result = store.apply(imported["preset_id"])
    assert state == {"threshold": 3}
    assert asset.read_bytes() == b"model-v1"
    assert result["preset"]["name"] == "task-a"
    assert store.pointers()["last_valid"] == imported["preset_id"]


def test_config_apply_rolls_back_components(tmp_path) -> None:
    state = {"first": 1, "second": 2}
    registry = ConfigRegistry()
    registry.register(ConfigComponent(
        "first",
        lambda: {"value": state["first"]},
        lambda value: None,
        lambda value: state.__setitem__("first", int(value["value"])),
    ))

    def apply_second(value: dict) -> None:
        if int(value["value"]) == 99:
            raise RuntimeError("simulated failure")
        state["second"] = int(value["value"])

    registry.register(ConfigComponent(
        "second",
        lambda: {"value": state["second"]},
        lambda value: None,
        apply_second,
    ))
    snapshot = registry.snapshot()
    snapshot["components"] = {"first": {"value": 8}, "second": {"value": 99}}

    try:
        registry.apply_snapshot(snapshot)
    except RuntimeError as exc:
        assert "simulated failure" in str(exc)
    else:
        raise AssertionError("apply_snapshot should fail")
    assert state == {"first": 1, "second": 2}


def test_session_and_preset_delete_clear_storage_and_pointers(tmp_path) -> None:
    session_store = SessionStore(tmp_path / "sessions")
    session_id, session_path = session_store.create("delete-me")
    assert session_store.delete(session_id) == {"deleted": session_id}
    assert not session_path.exists()
    with pytest.raises(ValueError, match="不存在"):
        session_store.delete(session_id)

    preset_store = PresetStore(tmp_path / "presets", ConfigRegistry())
    saved = preset_store.save("delete-me")
    preset_store.mark(saved["preset_id"], "last_valid")
    preset_store.mark(saved["preset_id"], "last_confirmed")
    result = preset_store.delete(saved["preset_id"])
    assert result["deleted"] == saved["preset_id"]
    assert preset_store.list() == []
    assert preset_store.pointers() == {"last_valid": None, "last_confirmed": None}


def test_import_rejects_windows_style_zip_traversal(tmp_path) -> None:
    registry = ConfigRegistry()
    store = PresetStore(tmp_path / "presets", registry)
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("..\\outside.txt", "unsafe")
    with pytest.raises(ValueError, match="越界"):
        store.import_bundle(payload.getvalue())
