from __future__ import annotations

from types import SimpleNamespace

from ball_tracking_desktop.config import ControlConfig
from ball_tracking_desktop.control import ControlBridge


class FakeService:
    def __init__(self) -> None:
        self.commands = []

    def submit_normalized_control(self, pan, tilt, **kwargs):
        self.commands.append((pan, tilt, kwargs))


def test_control_is_dry_run_by_default() -> None:
    service = FakeService()
    bridge = ControlBridge(ControlConfig(enabled=False, dry_run=True), service=service)
    state = bridge.update(SimpleNamespace(balls=()), (100, 100))
    assert not state.enabled
    assert service.commands == []


def test_target_offset_is_normalized() -> None:
    service = FakeService()
    config = ControlConfig(enabled=True, dry_run=False, min_confidence=0.1)
    bridge = ControlBridge(config, service=service)
    bridge.started = True
    ball = SimpleNamespace(confidence=0.9, radius_px=10.0, center_px=(75.0, 25.0))
    state = bridge.update(SimpleNamespace(balls=(ball,)), (100, 100))
    assert state.enabled
    assert state.pan > 0
    assert state.tilt < 0
    assert service.commands[0][0] == state.pan
