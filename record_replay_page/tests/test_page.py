from __future__ import annotations

from types import SimpleNamespace

from flask import Flask

from record_replay_page.app import create_blueprint


class _PresetStore:
    def __init__(self) -> None:
        self.saved = []

    def list(self):
        return []

    def pointers(self):
        return {"last_valid": None, "last_confirmed": None}

    def save(self, name, *, notes="", full=False):
        self.saved.append((name, notes, full))
        return {"preset_id": "demo/revision", "name": name}

    @staticmethod
    def delete(preset_id):
        return {"deleted": preset_id}


class _SessionStore:
    @staticmethod
    def list_sessions():
        return []


class _Service:
    def __init__(self) -> None:
        self.recorder = SimpleNamespace(running=False)
        self.preset_store = _PresetStore()
        self.session_store = _SessionStore()

    @staticmethod
    def delete_session(session_id):
        return {"deleted": session_id}

    @staticmethod
    def status():
        return {
            "recorder": {"running": False, "disk": {"free_bytes": 1}},
            "replay": {"state": "idle"},
            "pointers": {},
            "components": [],
            "replay_modules": [],
        }


def test_independent_page_and_basic_apis() -> None:
    service = _Service()
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(service))
    client = app.test_client()

    assert client.get("/record-replay/").status_code == 200
    assert client.get("/record-replay/api/health").get_json()["ok"] is True
    assert client.get("/record-replay/api/sessions").get_json() == {"sessions": []}
    response = client.post(
        "/record-replay/api/presets",
        json={"name": "现场任务", "notes": "A", "full": True},
    )
    assert response.status_code == 201
    assert service.preset_store.saved == [("现场任务", "A", True)]
    assert client.delete("/record-replay/api/presets/demo/revision").get_json() == {"deleted": "demo/revision"}
    assert client.delete("/record-replay/api/sessions/demo").get_json() == {"deleted": "demo"}


def test_preset_body_must_be_object() -> None:
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(_Service()))
    response = app.test_client().post("/record-replay/api/presets", json=["bad"])
    assert response.status_code == 400
