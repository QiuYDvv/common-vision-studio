from __future__ import annotations

import base64
from pathlib import Path

from flask import Flask, jsonify, request

from main_page.platform import MODULES, PlatformSettings, register_platform


class StubService:
    def __init__(self, *, running: bool = False, error: str | None = None) -> None:
        self.running = running
        self.error = error
        self.stopped = False

    def status(self):
        return {"running": self.running, "last_error": self.error}

    def stop(self):
        self.stopped = True


class FailingStatusService(StubService):
    def status(self):
        raise RuntimeError("rtsp://user:secret@camera/live?token=hidden")


class MissingModelService(StubService):
    def status(self):
        return {"running": False, "model_exists": False}


def make_app(settings: PlatformSettings | None = None, *, failing: bool = False) -> Flask:
    template_root = Path(__file__).resolve().parents[1] / "templates"
    app = Flask(__name__, template_folder=str(template_root))
    services = {item["key"]: StubService(running=item["key"] == "video_source") for item in MODULES}
    if failing:
        services["ball_tracking"] = FailingStatusService()

    @app.get("/")
    def index():
        return "ok"

    @app.post("/api/echo")
    def echo():
        return jsonify({"size": len(request.get_data())})

    @app.get("/api/fail")
    def fail():
        raise RuntimeError("private failure")

    register_platform(
        app,
        settings or PlatformSettings(environment="test", access_log=False, json_logs=False),
        services,
    )
    return app


def test_health_status_metrics_and_security_headers() -> None:
    app = make_app()
    client = app.test_client()
    response = client.get("/healthz", headers={"X-Request-ID": "acceptance-123"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "acceptance-123"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]

    payload = client.get("/api/system/status").get_json()
    assert len(payload["modules"]) == len(MODULES)
    assert sum(item["running"] for item in payload["modules"]) == 1
    assert payload["metrics"]["requests_total"] >= 1


def test_status_failure_is_isolated_and_internal_error_is_redacted() -> None:
    app = make_app(failing=True)
    client = app.test_client()
    status = client.get("/api/system/status").get_json()
    tracking = next(item for item in status["modules"] if item["key"] == "ball_tracking")
    assert tracking["ok"] is False
    assert tracking["state"] == "error"
    assert "secret" not in tracking["detail"]
    assert "hidden" not in tracking["detail"]

    response = client.get("/api/fail")
    assert response.status_code == 500
    payload = response.get_json()
    assert payload["error"]["code"] == "internal_error"
    assert "private failure" not in response.get_data(as_text=True)
    assert payload["error"]["request_id"]


def test_missing_task_model_is_reported_as_blocked() -> None:
    app = make_app()
    app.extensions["common_vision_runtime"].services["ball_tracking"] = MissingModelService()

    payload = app.test_client().get("/api/system/status").get_json()
    tracking = next(item for item in payload["modules"] if item["key"] == "ball_tracking")

    assert payload["ok"] is False
    assert tracking == {
        **next(item for item in MODULES if item["key"] == "ball_tracking"),
        "ok": False,
        "running": False,
        "state": "blocked",
        "detail": "缺少任务模型，请按部署文档安装后再启动该模块",
    }


def test_basic_and_bearer_authentication() -> None:
    token = "a-very-long-test-token"
    app = make_app(PlatformSettings(environment="test", access_token=token, access_log=False))
    client = app.test_client()
    assert client.get("/healthz").status_code == 200
    assert client.get("/").status_code == 401
    assert client.get("/api/system/status", headers={"Authorization": f"Bearer {token}"}).status_code == 200

    credentials = base64.b64encode(f"admin:{token}".encode()).decode()
    assert client.get("/", headers={"Authorization": f"Basic {credentials}"}).status_code == 200
    assert client.get("/", headers={"Authorization": "Bearer wrong-token"}).status_code == 401


def test_cross_origin_writes_are_rejected() -> None:
    app = make_app()
    client = app.test_client()
    assert client.post("/api/echo", data=b"ok").status_code == 200
    response = client.post("/api/echo", data=b"blocked", headers={"Origin": "https://evil.example"})
    assert response.status_code == 403
    assert response.get_json()["error"]["code"] == "origin_rejected"
    assert client.post("/api/echo", data=b"ok", headers={"Origin": "http://localhost"}).status_code == 200
    assert client.post("/api/echo", data=b"blocked", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_upload_limit_returns_structured_error() -> None:
    app = make_app(PlatformSettings(environment="test", max_content_length=1024, access_log=False))
    response = app.test_client().post(
        "/api/echo",
        data=b"x" * 2048,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "payload_too_large"
