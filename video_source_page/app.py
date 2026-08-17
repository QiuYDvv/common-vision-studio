"""Video source selection, monitoring and profile APIs."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from flask import Blueprint, Response, jsonify, render_template, request

from .core.manager import PROFILE_ROOT, VideoSourceManager
from .core.models import VideoSourceSettings

PROFILE_NAME = re.compile(r"[\w\-\u4e00-\u9fff]{1,48}")
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ts", ".webm"}


def create_blueprint(
    service: VideoSourceManager,
    profile_root: Path = PROFILE_ROOT,
) -> Blueprint:
    page = Blueprint(
        "video_source", __name__, url_prefix="/video-source",
        template_folder="templates", static_folder="static",
    )
    profiles = Path(profile_root).resolve()
    profiles.mkdir(parents=True, exist_ok=True)

    def action(callback: Callable[[], Any], success: int = 200) -> Response:
        try:
            return jsonify(callback()), success
        except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return jsonify({"error": str(exc)}), 400

    def profile_path(name: str) -> Path:
        if not PROFILE_NAME.fullmatch(name):
            raise ValueError("配置名称只能包含中文、字母、数字、下划线或短横线")
        return profiles / f"{name}.json"

    def load_profile(name: str) -> VideoSourceSettings:
        path = profile_path(name)
        if not path.is_file():
            raise ValueError("配置不存在")
        values = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("配置文件必须是 JSON 对象")
        return VideoSourceSettings.from_mapping(values)

    def list_profiles() -> list[dict[str, Any]]:
        values: list[dict[str, Any]] = []
        for path in sorted(profiles.glob("*.json")):
            try:
                settings = load_profile(path.stem)
                values.append({"name": path.stem, "settings": settings.to_dict()})
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                values.append({"name": path.stem, "error": str(exc)})
        return values

    def save_profile(name: str) -> dict[str, Any]:
        payload = request.get_json(silent=True) or {}
        settings = VideoSourceSettings.from_mapping(payload, service.settings) if payload else service.settings
        path = profile_path(name)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(settings.to_dict(redact=False), ensure_ascii=False, indent=2), encoding="utf-8")
        if os.name != "nt":
            os.chmod(temporary, 0o600)
        temporary.replace(path)
        return {"saved": name, "settings": settings.to_dict()}

    def activate_profile(name: str) -> dict[str, Any]:
        settings = load_profile(name)
        service.configure(settings.to_dict(redact=False))
        service.acquire("video_source_page")
        return service.status()

    def delete_profile(name: str) -> dict[str, Any]:
        path = profile_path(name)
        if not path.is_file():
            raise ValueError("配置不存在")
        path.unlink()
        return {"deleted": name}

    def media_files() -> list[str]:
        return [
            path.relative_to(service.media_root).as_posix()
            for path in sorted(service.media_root.rglob("*"))
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        ]

    page.add_url_rule("/", "index", lambda: render_template("video_source/index.html", base_url=page.url_prefix))
    page.add_url_rule("/video_feed", "video_feed", lambda: Response(
        service.frames(), mimetype="multipart/x-mixed-replace; boundary=frame",
    ))
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule("/api/configure", "configure", lambda: action(
        lambda: {"settings": service.configure(request.get_json(silent=True) or {}), "status": service.status()},
    ), methods=["POST"])
    page.add_url_rule("/api/start", "start", lambda: action(lambda: (service.acquire("video_source_page"), service.status())[1]), methods=["POST"])
    page.add_url_rule("/api/stop", "stop", lambda: action(lambda: (service.release("video_source_page"), service.status())[1]), methods=["POST"])
    page.add_url_rule("/api/files", "files", lambda: jsonify({"files": media_files()}))
    page.add_url_rule("/api/profiles", "profiles", lambda: jsonify({"profiles": list_profiles()}))
    page.add_url_rule("/api/profiles/<name>", "save_profile", lambda name: action(lambda: save_profile(name)), methods=["POST"])
    page.add_url_rule("/api/profiles/<name>/activate", "activate_profile", lambda name: action(lambda: activate_profile(name)), methods=["POST"])
    page.add_url_rule("/api/profiles/<name>", "delete_profile", lambda name: action(lambda: delete_profile(name)), methods=["DELETE"])
    return page
