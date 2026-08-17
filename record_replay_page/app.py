"""录制回放与配置快照独立 Flask Blueprint。"""

from __future__ import annotations

import zipfile
from collections.abc import Callable
from io import BytesIO
from typing import Any

from flask import Blueprint, Response, jsonify, render_template, request, send_file

from .service import RecordReplayService


def create_blueprint(service: RecordReplayService) -> Blueprint:
    page = Blueprint(
        "record_replay",
        __name__,
        url_prefix="/record-replay",
        template_folder="templates",
        static_folder="static",
    )

    def body() -> dict[str, Any]:
        value = request.get_json(silent=True) or {}
        if not isinstance(value, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return value

    def action(callback: Callable[[], Any], success: int = 200) -> Response:
        try:
            return jsonify(callback()), success
        except (OSError, RuntimeError, TypeError, ValueError, zipfile.BadZipFile) as exc:
            return jsonify({"error": str(exc)}), 400

    def save_current_preset() -> dict[str, Any]:
        payload = body()
        return service.preset_store.save(
            str(payload.get("name", "")),
            notes=str(payload.get("notes", "")),
            full=bool(payload.get("full", False)),
        )

    page.add_url_rule(
        "/",
        "index",
        lambda: render_template("record_replay/index.html", base_url=page.url_prefix),
    )
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule(
        "/api/health",
        "health",
        lambda: jsonify({"ok": True, "recording": service.recorder.running}),
    )
    page.add_url_rule(
        "/api/recordings/start",
        "start_recording",
        lambda: action(lambda: service.start_recording(body())),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/recordings/stop",
        "stop_recording",
        lambda: action(service.stop_recording),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/sessions",
        "sessions",
        lambda: jsonify({"sessions": service.session_store.list_sessions()}),
    )
    page.add_url_rule(
        "/api/sessions/<session_id>",
        "session_detail",
        lambda session_id: action(lambda: service.session_detail(session_id)),
    )
    page.add_url_rule(
        "/api/sessions/<session_id>",
        "delete_session",
        lambda session_id: action(lambda: service.delete_session(session_id)),
        methods=["DELETE"],
    )
    page.add_url_rule(
        "/api/sessions/<session_id>/timeline",
        "timeline",
        lambda session_id: action(lambda: service.timeline(session_id, limit=int(request.args.get("limit", 500)))),
    )

    page.add_url_rule(
        "/api/sessions/<session_id>/playback",
        "playback_info",
        lambda session_id: action(lambda: service.playback_info(session_id)),
    )

    @page.get("/api/sessions/<session_id>/frame")
    def playback_frame(session_id: str) -> Response:
        try:
            track = str(request.args.get("track", "source"))
            values = {
                name: (None if request.args.get(name) in (None, "") else int(request.args[name]))
                for name in ("index", "frame_id", "at_ns")
            }
            payload, metadata = service.playback_frame(session_id, track, **values)
            response = Response(payload, mimetype="image/jpeg")
            response.headers["Cache-Control"] = "no-store, max-age=0"
            response.headers["X-Playback-Track"] = metadata["track"]
            response.headers["X-Playback-Index"] = str(metadata["index"])
            response.headers["X-Playback-Frame-Id"] = str(metadata["frame_id"])
            response.headers["X-Playback-Capture-Ns"] = str(metadata["capture_monotonic_ns"])
            return response
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @page.get("/api/sessions/<session_id>/source.mjpeg")
    def playback(session_id: str) -> Response:
        try:
            frames = service.playback_frames(session_id, fps=float(request.args.get("fps", 12.0)))
            return Response(frames, mimetype="multipart/x-mixed-replace; boundary=frame")
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    page.add_url_rule(
        "/api/config/snapshot",
        "snapshot",
        lambda: jsonify(service.registry.snapshot()),
    )
    page.add_url_rule(
        "/api/presets",
        "presets",
        lambda: jsonify({"presets": service.preset_store.list(), "pointers": service.preset_store.pointers()}),
    )
    page.add_url_rule(
        "/api/presets",
        "save_preset",
        lambda: action(save_current_preset, success=201),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/presets/<path:preset_id>",
        "preset_detail",
        lambda preset_id: action(lambda: service.preset_store.load(preset_id)),
    )
    page.add_url_rule(
        "/api/presets/<path:preset_id>/apply",
        "apply_preset",
        lambda preset_id: action(lambda: service.preset_store.apply(preset_id)),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/presets/<path:preset_id>/confirm",
        "confirm_preset",
        lambda preset_id: action(lambda: service.preset_store.mark(preset_id, "last_confirmed")),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/presets/<path:preset_id>",
        "delete_preset",
        lambda preset_id: action(lambda: service.preset_store.delete(preset_id)),
        methods=["DELETE"],
    )

    @page.get("/api/presets/<path:preset_id>/export")
    def export_preset(preset_id: str):
        try:
            data = service.preset_store.export_bundle(preset_id)
            filename = preset_id.replace("/", "_") + ".cvconfig"
            return send_file(
                BytesIO(data),
                mimetype="application/zip",
                as_attachment=True,
                download_name=filename,
            )
        except (OSError, RuntimeError, TypeError, ValueError, zipfile.BadZipFile) as exc:
            return jsonify({"error": str(exc)}), 400

    @page.post("/api/presets/import")
    def import_preset() -> Response:
        upload = request.files.get("file")
        if upload is None:
            return jsonify({"error": "请选择 .cvconfig 文件"}), 400
        return action(
            lambda: service.preset_store.import_bundle(upload.read(512 * 1024 * 1024 + 1)),
            success=201,
        )

    page.add_url_rule(
        "/api/replays",
        "start_replay",
        lambda: action(lambda: service.start_replay(body()), success=202),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/replays/status",
        "replay_status",
        lambda: jsonify(service.status()["replay"]),
    )
    page.add_url_rule(
        "/api/sessions/<session_id>/runs",
        "runs",
        lambda session_id: action(lambda: {"runs": service.replay_runner.list_runs(session_id)}),
    )
    page.add_url_rule(
        "/api/compare",
        "compare",
        lambda: action(lambda: service.compare_runs(body())),
        methods=["POST"],
    )
    return page
