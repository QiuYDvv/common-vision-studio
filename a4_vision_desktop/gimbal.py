from __future__ import annotations

from dataclasses import dataclass

from gimbal_comm import GimbalClient, GimbalCommConfig
from gimbal_comm.models import ControlSetpoint

from .config import GimbalConfig


@dataclass(slots=True)
class GimbalOutput:
    """桌面模板的串口安全适配层，不复制协议实现。"""

    config: GimbalConfig
    client: GimbalClient | None = None
    started: bool = False
    ready: bool = False

    def __post_init__(self) -> None:
        self.config.validate()
        if self.client is None:
            self.client = GimbalClient(GimbalCommConfig(
                port=self.config.port,
                baudrate=self.config.baudrate,
                estop_on_stop=True,
            ))

    def start(self) -> bool:
        if not self.config.enabled:
            return False
        assert self.client is not None
        self.client.start()
        self.started = True
        self.ready = self.client.wait_until_connected(self.config.connect_timeout_seconds)
        return self.ready

    def command_for(self, vision: object | None) -> ControlSetpoint:
        if vision is None or not bool(getattr(vision, "control_allowed", False)):
            return ControlSetpoint(0.0, 0.0, 0, 0, enable=False, laser_on=False)
        control = vision.control
        return ControlSetpoint(
            float(control.pan) * self.config.angle_scale_deg,
            float(control.tilt) * self.config.gz_scale_dps,
            int(self.config.motor_r_target_velocity),
            int(self.config.motor_l_target_velocity),
            enable=True,
            laser_on=bool(self.config.laser_on and self.config.laser_authorized),
        )

    def send(self, vision: object | None) -> bool:
        if not self.config.enabled or not self.started or not self.ready:
            return False
        assert self.client is not None
        command = self.command_for(vision)
        try:
            return bool(self.client.send_control(
                command.target_angle_deg,
                command.target_gz_dps,
                command.motorR_target_velocity,
                command.motorL_target_velocity,
                enable=command.enable,
                laser_on=command.laser_on,
            ))
        except (OSError, RuntimeError):
            return False

    def emergency_stop(self) -> None:
        if self.client is None or not self.started:
            return
        self.ready = False
        try:
            self.client.emergency_stop(wait_ack=False)
        except (OSError, RuntimeError):
            pass

    def status_text(self) -> str:
        if not self.config.enabled:
            return "gimbal=disabled"
        if self.client is None:
            return "gimbal=unavailable"
        return f"gimbal={self.client.get_link_status().state.value}"

    def close(self) -> None:
        if self.client is None:
            return
        self.client.stop()
        self.started = False
        self.ready = False
