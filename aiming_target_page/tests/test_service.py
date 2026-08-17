from __future__ import annotations

import time
from types import SimpleNamespace

from aiming_target_page.app import AimingSettings, AimingTargetService
from camera_capture_page.app import CameraCaptureService, CaptureSettings


def test_service_runs_on_shared_synthetic_camera() -> None:
    camera = CameraCaptureService(CaptureSettings(width=160, height=120, fps=30), synthetic=True)
    service = AimingTargetService(camera)
    try:
        service.start()
        deadline = time.monotonic() + 2.0
        while service.processed_frames == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        state = service.status()
        assert state["running"]
        assert state["processed_frames"] > 0
        assert state["camera"]["active_backend"] == "synthetic"
    finally:
        service.stop()
        assert not service.running


def test_service_settings_validate_and_round_trip() -> None:
    camera = CameraCaptureService(synthetic=True)
    service = AimingTargetService(camera)
    settings = service.update_settings({"mode": "ring_time", "ring_radii_mm": "60,80", "seconds_per_ring": 3.0, "ring_loop": True})
    assert settings["mode"] == "ring_time"
    assert settings["ring_radii_mm"] == (60.0, 80.0)
    assert settings["ring_loop"] is True


def test_laser_reference_api_persists_samples(tmp_path) -> None:
    camera = CameraCaptureService(synthetic=True)
    service = AimingTargetService(
        camera,
        AimingSettings(laser_reference_path=str(tmp_path / "laser_reference.json")),
    )
    saved = service.save_laser_reference_sample({"board_height_px": 240, "u": 321.0, "v": 239.0})
    assert saved["calibrated"]
    assert saved["samples"] == 1
    assert (tmp_path / "laser_reference.json").exists()


def test_laser_reference_api_captures_current_frame(tmp_path, monkeypatch) -> None:
    camera = CameraCaptureService(synthetic=True)
    service = AimingTargetService(
        camera,
        AimingSettings(laser_reference_path=str(tmp_path / "laser_reference.json")),
    )
    service.last_result = SimpleNamespace(
        laser_pixel=(321.5, 239.25),
        laser_detected=True,
        debug={"board_height_px": 240.75},
    )
    service.status = lambda: {
        "laser_reference": {
            "calibrated": service.laser_reference.calibrated,
            "samples": len(service.laser_reference.samples),
        }
    }
    service.stop = lambda: None
    service.start = lambda: None
    monkeypatch.setattr(AimingTargetService, "running", property(lambda self: True))

    saved_default = service.save_laser_reference_default({"use_current": True})
    saved_sample = service.save_laser_reference_sample({"use_current": True})

    assert saved_default["calibrated"]
    assert saved_sample["samples"] == 1
    model = service.laser_reference
    assert model.default_pixel == (321.5, 239.25)
    assert model.samples[0].board_height_px == 240.75
    assert model.samples[0].u == 321.5
    assert model.samples[0].v == 239.25
