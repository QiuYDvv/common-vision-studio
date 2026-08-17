"""Ball-to-gimbal mapping with explicit dry-run and stale-result safety."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gimbal_comm import GimbalCommConfig
from gimbal_control_page.app import GimbalControlService, GimbalControlSettings

from .config import ControlConfig


@dataclass(frozen=True, slots=True)
class ControlState:
    enabled: bool
    sent: bool
    pan: float
    tilt: float
    reason: str


class ControlBridge:
    def __init__(self, config: ControlConfig, service: GimbalControlService | None = None) -> None:
        self.config = config
        self.service = service or self._make_service(config)
        self.started = False
        self.last_state = ControlState(False, False, 0.0, 0.0, "not_started")

    @staticmethod
    def _make_service(config: ControlConfig) -> GimbalControlService:
        return GimbalControlService(
            config=GimbalCommConfig(port=config.port, baudrate=config.baudrate),
            settings=GimbalControlSettings(
                output_hz=config.output_hz,
                stale_after_seconds=config.stale_after_seconds,
                laser_authorized=False,
                aiming_angle_scale_deg=config.angle_scale_deg,
                aiming_gz_scale_dps=config.gz_scale_dps,
                aiming_motorR_target_velocity=config.motor_r_velocity,
                aiming_motorL_target_velocity=config.motor_l_velocity,
            ),
        )

    def start(self) -> None:
        if self.config.enabled and not self.config.dry_run:
            self.service.start()
            self.started = True
        else:
            self.started = False

    def stop(self) -> None:
        if self.started:
            self.service.stop()
        self.started = False
        self.last_state = ControlState(False, False, 0.0, 0.0, "stopped")

    def emergency_stop(self) -> None:
        if self.started:
            self.service.emergency_stop(wait_ack=False)
        self.last_state = ControlState(False, False, 0.0, 0.0, "emergency_stop")

    def _submit(self, pan: float, tilt: float, enabled: bool, reason: str) -> bool:
        if not self.started:
            return False
        self.service.submit_normalized_control(
            pan,
            tilt,
            enable=enabled,
            laser_on=False,
            source="ball_tracking_desktop",
        )
        return True

    def update(
        self,
        detection: Any,
        frame_size: tuple[int, int],
        offset_xy: tuple[int, int] = (0, 0),
        result_age_ms: float = 0.0,
    ) -> ControlState:
        width, height = frame_size
        balls = [
            ball for ball in getattr(detection, "balls", ())
            if float(getattr(ball, "confidence", 0.0)) >= self.config.min_confidence
            and bool(getattr(ball, "geometry_valid", True))
            and str(getattr(ball, "track_state", "confirmed")) == "confirmed"
            and float(getattr(ball, "measurement_confidence", getattr(ball, "confidence", 0.0)))
            >= self.config.min_confidence
        ]
        if not balls:
            sent = self._submit(0.0, 0.0, False, "no_target")
            self.last_state = ControlState(False, sent, 0.0, 0.0, "no_target")
            return self.last_state
        if result_age_ms > self.config.stale_after_seconds * 1000.0:
            sent = self._submit(0.0, 0.0, False, "stale_result")
            self.last_state = ControlState(False, sent, 0.0, 0.0, "stale_result")
            return self.last_state

        ball = max(
            balls,
            key=lambda item: (
                float(getattr(item, "measurement_confidence", item.confidence)),
                float(item.confidence),
                float(item.radius_px),
            ),
        )
        center_x = float(ball.center_px[0]) + float(offset_xy[0])
        center_y = float(ball.center_px[1]) + float(offset_xy[1])
        pan = max(-1.0, min(1.0, (center_x / max(1.0, width) - 0.5) * 2.0))
        tilt = max(-1.0, min(1.0, (center_y / max(1.0, height) - 0.5) * 2.0))
        if abs(pan) < self.config.deadband:
            pan = 0.0
        if abs(tilt) < self.config.deadband:
            tilt = 0.0
        if self.config.invert_pan:
            pan = -pan
        if self.config.invert_tilt:
            tilt = -tilt
        sent = self._submit(pan, tilt, True, "target")
        self.last_state = ControlState(True, sent, pan, tilt, "target")
        return self.last_state

    def status_text(self) -> str:
        mode = "ON" if self.started else ("DRY" if self.config.dry_run else "OFF")
        return f"CTRL {mode} {self.last_state.reason} p={self.last_state.pan:+.2f} t={self.last_state.tilt:+.2f}"


__all__ = ["ControlBridge", "ControlState"]
