from __future__ import annotations

from types import SimpleNamespace

from a4_vision_desktop.config import GimbalConfig
from a4_vision_desktop.gimbal import GimbalOutput


def test_gimbal_maps_normalized_control() -> None:
    output = GimbalOutput(GimbalConfig(angle_scale_deg=2.0, gz_scale_dps=3.0))
    vision = SimpleNamespace(
        control_allowed=True,
        control=SimpleNamespace(pan=0.25, tilt=-0.5),
    )

    command = output.command_for(vision)

    assert command.target_angle_deg == 0.5
    assert command.target_gz_dps == -1.5
    assert command.enable is True


def test_gimbal_disables_control_without_valid_result() -> None:
    output = GimbalOutput(GimbalConfig())
    command = output.command_for(None)

    assert command.enable is False
    assert command.target_angle_deg == 0.0
    assert command.target_gz_dps == 0.0


def test_laser_requires_explicit_authorization() -> None:
    vision = SimpleNamespace(
        control_allowed=True,
        control=SimpleNamespace(pan=0.0, tilt=0.0),
    )
    output = GimbalOutput(GimbalConfig(laser_on=True))
    assert output.command_for(vision).laser_on is False

    output = GimbalOutput(GimbalConfig(laser_on=True, laser_authorized=True))
    assert output.command_for(vision).laser_on is True
