from __future__ import annotations

import zipfile
from pathlib import Path
from time import monotonic, sleep

import pytest
import serial

from camera_capture_page import app as camera_capture_module
from gimbal_comm.mock_transport import MockTransport
from main_page import doctor as doctor_module
from main_page.app import build_runtime_app
from main_page.doctor import report
from main_page.paths import RuntimePaths, default_data_dir
from main_page.platform import PlatformSettings
from main_page.runtime import RuntimeSettings, argument_parser, default_camera_backend
from scripts.package_release import PROJECT_ROOT, build


def test_runtime_environment_and_cli_override(monkeypatch) -> None:
    monkeypatch.setenv("COMMON_VISION_CAMERA_BACKEND", "opencv")
    monkeypatch.setenv("COMMON_VISION_CAMERA_WIDTH", "640")
    monkeypatch.setenv("COMMON_VISION_SYNTHETIC", "true")
    defaults = RuntimeSettings.from_env()
    assert defaults.camera_backend == "opencv"
    assert defaults.width == 640
    assert defaults.synthetic is True

    args = argument_parser(defaults).parse_args(["--width", "800", "--no-synthetic"])
    settings = RuntimeSettings.from_namespace(args)
    assert settings.width == 800
    assert settings.synthetic is False


def test_default_camera_backend_matches_host_platform(monkeypatch) -> None:
    assert default_camera_backend("Windows") == "opencv"
    assert default_camera_backend("Darwin") == "opencv"
    assert default_camera_backend("Linux") == "picamera2"
    monkeypatch.delenv("COMMON_VISION_CAMERA_BACKEND", raising=False)
    assert RuntimeSettings().camera_backend == default_camera_backend()
    assert RuntimeSettings.from_env().camera_backend == default_camera_backend()


def test_demo_mode_overrides_every_hardware_setting(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        demo=True,
        data_dir=str(tmp_path),
        host="0.0.0.0",
        server="waitress",
        camera_backend="picamera2",
        synthetic=False,
        video_source_type="rtsp",
        video_source_uri="rtsp://user:secret@example.invalid/live",
        tracking_model="private-model",
        gimbal_port="COM99",
    )
    assert settings.host == "127.0.0.1"
    assert settings.server == "development"
    assert settings.camera_backend == "opencv"
    assert settings.synthetic is True
    assert settings.video_source_type == "local"
    assert settings.video_source_uri == ""
    assert settings.tracking_model is None
    assert settings.gimbal_port == "demo://in-process"


def test_runtime_paths_keep_relative_layout_below_data_root(tmp_path: Path) -> None:
    paths = RuntimePaths.from_value(tmp_path)
    assert paths.path("camera_calibration_page/outputs/result.npz") == (
        tmp_path / "camera_calibration_page/outputs/result.npz"
    ).resolve()
    absolute = (tmp_path / "outside.json").resolve()
    assert paths.path(absolute) == absolute


def test_data_dir_default_environment_and_cli_precedence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("COMMON_VISION_DATA_DIR", raising=False)
    assert Path(RuntimeSettings.from_env().data_dir) == default_data_dir()

    environment_root = tmp_path / "environment"
    cli_root = tmp_path / "cli"
    monkeypatch.setenv("COMMON_VISION_DATA_DIR", str(environment_root))
    defaults = RuntimeSettings.from_env()
    assert Path(defaults.data_dir) == environment_root

    args = argument_parser(defaults).parse_args(["--data-dir", str(cli_root)])
    assert Path(RuntimeSettings.from_namespace(args).data_dir) == cli_root


def test_runtime_rejects_invalid_or_incomplete_configuration() -> None:
    with pytest.raises(ValueError, match="非本地视频源"):
        RuntimeSettings(video_source_type="rtsp", video_source_uri="")
    with pytest.raises(ValueError, match="port"):
        RuntimeSettings(port=70000)
    with pytest.raises(ValueError, match="track_scale"):
        RuntimeSettings(tracking_track_scale=2.0)


def test_complete_app_smoke_in_synthetic_mode() -> None:
    app = build_runtime_app(
        RuntimeSettings(synthetic=True, camera_backend="opencv"),
        PlatformSettings(environment="test", access_log=False, json_logs=False),
    )
    try:
        client = app.test_client()
        assert client.get("/").status_code == 200
        assert client.get("/readyz").get_json()["ok"] is True
        status = client.get("/api/system/status").get_json()
        assert len(status["modules"]) == len(app.extensions["common_vision_services"])
        assert b"Common Vision Studio" in client.get("/").data
    finally:
        app.extensions["common_vision_runtime"].close()


def test_navigation_calibration_uses_runtime_data_root(tmp_path: Path) -> None:
    calibration = "calibration/custom-result.npz"
    app = build_runtime_app(
        RuntimeSettings(
            synthetic=True,
            camera_backend="opencv",
            data_dir=str(tmp_path),
            world_calibration=calibration,
        ),
        PlatformSettings(environment="test", access_log=False, json_logs=False),
    )
    try:
        navigation = app.extensions["common_vision_services"]["vehicle_navigation"]
        assert Path(navigation.status()["calibration"]["path"]) == (tmp_path / calibration).resolve()
    finally:
        app.extensions["common_vision_runtime"].close()


def test_demo_app_never_opens_camera_or_serial(tmp_path: Path, monkeypatch) -> None:
    def reject_hardware(*_args, **_kwargs):
        raise AssertionError("demo attempted to open physical hardware")

    monkeypatch.setattr(camera_capture_module.cv2, "VideoCapture", reject_hardware)
    monkeypatch.setattr(serial, "Serial", reject_hardware)
    app = build_runtime_app(
        RuntimeSettings(demo=True, data_dir=str(tmp_path)),
        PlatformSettings(environment="production", access_log=False, json_logs=False),
    )
    try:
        gimbal = app.extensions["common_vision_services"]["gimbal_control"]
        assert isinstance(gimbal.client._transport, MockTransport)
        assert gimbal.settings.laser_authorized is False
        assert app.config["COMMON_VISION_RUNTIME_SETTINGS"]["demo"] is True
        assert Path(app.config["COMMON_VISION_RUNTIME_SETTINGS"]["data_dir"]) == tmp_path
        response = app.test_client().get("/")
        assert response.status_code == 200
        assert b"DEMO / SYNTHETIC" in response.data

        camera = app.extensions["common_vision_services"]["camera_capture"].local_service
        camera.start()
        deadline = monotonic() + 2.0
        while camera.latest_frame_copy() is None and monotonic() < deadline:
            sleep(0.01)
        assert camera.active_backend == "synthetic"
        assert camera.latest_frame_copy() is not None
    finally:
        app.extensions["common_vision_runtime"].close()


def test_doctor_report_has_machine_readable_summary(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("COMMON_VISION_DATA_DIR", str(tmp_path))
    payload = report()
    assert payload["version"] == "1.2.0"
    assert payload["summary"]["checks"] == len(payload["checks"])
    assert any(item["key"] == "configuration" for item in payload["checks"])


def test_doctor_reports_windows_camera_and_serial_devices(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("COMMON_VISION_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(doctor_module, "_operating_system", lambda: "nt")
    monkeypatch.setattr(
        doctor_module,
        "_windows_camera_devices",
        lambda: (["USB Test Camera"], None),
    )
    monkeypatch.setattr(
        doctor_module,
        "_serial_devices",
        lambda _system_name: (["COM7"], None),
    )

    checks = {item.key: item for item in doctor_module.collect_checks()}
    assert checks["camera_devices"].ok is True
    assert "USB Test Camera" in checks["camera_devices"].message
    assert checks["serial_devices"].ok is True
    assert "COM7" in checks["serial_devices"].message


def test_release_builder_excludes_untracked_runtime_files(tmp_path) -> None:
    markers = [
        PROJECT_ROOT / ".venv-train" / "release-regression-secret.txt",
        PROJECT_ROOT / ".pytest_cache" / "release-regression-cache.txt",
        PROJECT_ROOT / "record_replay_page/data/sessions/release-regression.mp4",
        PROJECT_ROOT / "ball_tracking_page/models/release-regression.onnx",
    ]
    try:
        for marker in markers:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("must never be released", encoding="utf-8")

        archive, checksum = build(tmp_path / "first", include_device_data=False)
        assert archive.is_file() and checksum.is_file()
        with zipfile.ZipFile(archive) as release:
            names = release.namelist()
        assert sum(name.endswith("/RELEASE_MANIFEST.json") for name in names) == 1
        assert not any("release-regression" in name for name in names)
        assert not any("/__pycache__/" in name or "/cpp/build/" in name for name in names)
        assert not any("/.venv" in name or "/.vscode/" in name for name in names)
        assert not any(name.endswith((".pyd", ".dll", ".pyc")) for name in names)

        second_archive, second_checksum = build(tmp_path / "second", include_device_data=False)
        assert archive.read_bytes() == second_archive.read_bytes()
        assert checksum.read_text(encoding="utf-8").split()[0] == second_checksum.read_text(encoding="utf-8").split()[0]
    finally:
        for marker in markers:
            marker.unlink(missing_ok=True)
