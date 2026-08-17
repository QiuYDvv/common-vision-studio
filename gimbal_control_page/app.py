from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from flask import Blueprint, Response, jsonify, render_template, request

from gimbal_comm import GimbalClient, GimbalCommConfig
from gimbal_comm.config import default_serial_port
from gimbal_comm.exceptions import GimbalCommError

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class QueuedControl:
    target_angle_deg: float
    target_gz_dps: float
    motorR_target_velocity: int
    motorL_target_velocity: int
    enable: bool
    laser_on: bool
    source: str
    submitted_monotonic: float


@dataclass(slots=True)
class GimbalControlSettings:
    output_hz: float = 50.0
    stale_after_seconds: float = 0.08
    laser_authorized: bool = False
    aiming_angle_scale_deg: float = 1.0
    aiming_gz_scale_dps: float = 1.0
    aiming_motorR_target_velocity: int = 0
    aiming_motorL_target_velocity: int = 0

    def validate(self) -> None:
        if not math.isfinite(self.output_hz) or self.output_hz <= 0:
            raise ValueError("output_hz 必须大于 0")
        if not math.isfinite(self.stale_after_seconds) or self.stale_after_seconds <= 0:
            raise ValueError("stale_after_seconds 必须大于 0")
        if not math.isfinite(self.aiming_angle_scale_deg) or self.aiming_angle_scale_deg < 0:
            raise ValueError("aiming_angle_scale_deg 必须是非负有限数")
        if not math.isfinite(self.aiming_gz_scale_dps) or self.aiming_gz_scale_dps < 0:
            raise ValueError("aiming_gz_scale_dps 必须是非负有限数")
        for name in ("aiming_motorR_target_velocity", "aiming_motorL_target_velocity"):
            value = getattr(self, name)
            if not -32768 <= int(value) <= 32767:
                raise ValueError(f"{name} 超出 int16 范围")


class GimbalControlService:
    """Own one GimbalClient and publish only the newest safe control command."""

    def __init__(
        self,
        client: GimbalClient | None = None,
        *,
        config: GimbalCommConfig | None = None,
        settings: GimbalControlSettings | None = None,
    ) -> None:
        self.settings = settings or GimbalControlSettings()
        self.settings.validate()
        self.client = client or GimbalClient(config or GimbalCommConfig())

        self._state_lock = threading.RLock()
        self._condition = threading.Condition(self._state_lock)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._latest_command: QueuedControl | None = None
        self._last_sent: QueuedControl | None = None
        self._last_sent_monotonic: float | None = None
        self._last_send_ok: bool | None = None
        self._last_send_error: str | None = None
        self._send_count = 0
        self._failed_send_count = 0
        self._estop_latched = False

    @property
    def running(self) -> bool:
        return bool(self._worker_thread and self._worker_thread.is_alive())

    @staticmethod
    def _clamp(value: Any, name: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 无效") from exc
        if not math.isfinite(number):
            raise ValueError(f"{name} 无效")
        return max(-1.0, min(1.0, number))

    def start(self) -> dict[str, Any]:
        with self._state_lock:
            if self.running:
                return self.status()
            self._stop_event.clear()
            self._latest_command = None
            self._last_sent = None
            self._last_sent_monotonic = None
            self._last_send_ok = None
            self._last_send_error = None
            self.client.start()
            self._worker_thread = threading.Thread(
                target=self._output_loop,
                name="GimbalControlOutput",
                daemon=True,
            )
            self._worker_thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        with self._condition:
            self._latest_command = None
            self._condition.notify_all()
        thread = self._worker_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._worker_thread = None

        try:
            if self.client.port_open:
                self.client.emergency_stop(wait_ack=False)
        except Exception as exc:
            with self._state_lock:
                self._last_send_error = str(exc)
        self.client.stop()
        with self._state_lock:
            self._estop_latched = True
        return self.status()

    @staticmethod
    def _finite(value: Any, name: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 无效") from exc
        if not math.isfinite(number):
            raise ValueError(f"{name} 无效")
        return number

    @staticmethod
    def _int16(value: Any, name: str) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 无效") from exc
        if not -32768 <= number <= 32767:
            raise ValueError(f"{name} 超出 int16 范围")
        return number

    def submit_control(
        self,
        target_angle_deg: float,
        target_gz_dps: float,
        motorR_target_velocity: int,
        motorL_target_velocity: int,
        *,
        enable: bool = True,
        laser_on: bool = False,
        source: str = "vision",
    ) -> dict[str, Any]:
        angle_value = self._finite(target_angle_deg, "target_angle_deg")
        gz_value = self._finite(target_gz_dps, "target_gz_dps")
        motor_r_value = self._int16(motorR_target_velocity, "motorR_target_velocity")
        motor_l_value = self._int16(motorL_target_velocity, "motorL_target_velocity")
        enabled = bool(enable)
        if not enabled:
            angle_value = 0.0
            gz_value = 0.0
            motor_r_value = 0
            motor_l_value = 0
        with self._condition:
            self._latest_command = QueuedControl(
                target_angle_deg=angle_value,
                target_gz_dps=gz_value,
                motorR_target_velocity=motor_r_value,
                motorL_target_velocity=motor_l_value,
                enable=enabled and not self._estop_latched,
                laser_on=bool(laser_on and enabled and self.settings.laser_authorized and not self._estop_latched),
                source=str(source or "unknown")[:64],
                submitted_monotonic=time.monotonic(),
            )
            self._condition.notify_all()
        return self.status()

    def submit_normalized_control(
        self,
        pan: float,
        tilt: float,
        *,
        enable: bool = True,
        laser_on: bool = False,
        source: str = "vision",
    ) -> dict[str, Any]:
        pan_value = self._clamp(pan, "pan")
        tilt_value = self._clamp(tilt, "tilt")
        return self.submit_control(
            pan_value * self.settings.aiming_angle_scale_deg,
            tilt_value * self.settings.aiming_gz_scale_dps,
            self.settings.aiming_motorR_target_velocity,
            self.settings.aiming_motorL_target_velocity,
            enable=enable,
            laser_on=laser_on,
            source=source,
        )

    def set_laser_authorized(self, authorized: bool) -> dict[str, Any]:
        with self._condition:
            self.settings.laser_authorized = bool(authorized)
            if not self.settings.laser_authorized and self._latest_command is not None:
                current = self._latest_command
                self._latest_command = QueuedControl(
                    target_angle_deg=current.target_angle_deg,
                    target_gz_dps=current.target_gz_dps,
                    motorR_target_velocity=current.motorR_target_velocity,
                    motorL_target_velocity=current.motorL_target_velocity,
                    enable=current.enable,
                    laser_on=False,
                    source=current.source,
                    submitted_monotonic=current.submitted_monotonic,
                )
        return self.status()

    def emergency_stop(self, *, wait_ack: bool = True) -> dict[str, Any]:
        with self._condition:
            self._estop_latched = True
            self._latest_command = None
            self._condition.notify_all()
        result = self.client.emergency_stop(wait_ack=wait_ack)
        return {"ack": None if result is None else result.name, **self.status()}

    def clear_emergency_stop(self, *, wait_ack: bool = True) -> dict[str, Any]:
        if not self.running:
            raise RuntimeError("云台通信尚未启动")
        if not self.client.is_connected:
            raise RuntimeError("尚未收到下位机有效遥测")
        result = self.client.clear_emergency_stop(wait_ack=wait_ack)
        with self._condition:
            self._estop_latched = False
            # Clearing E-stop never replays an old command.
            self._latest_command = None
        return {"ack": None if result is None else result.name, **self.status()}

    def _effective_command(self) -> QueuedControl:
        now = time.monotonic()
        with self._state_lock:
            command = self._latest_command
            if (
                command is None
                or now - command.submitted_monotonic > self.settings.stale_after_seconds
                or self._estop_latched
            ):
                return QueuedControl(0.0, 0.0, 0, 0, False, False, "failsafe", now)
            return command

    def _output_loop(self) -> None:
        period = 1.0 / self.settings.output_hz
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            wait_seconds = max(0.0, next_tick - time.monotonic())
            with self._condition:
                if wait_seconds > 0:
                    self._condition.wait(timeout=wait_seconds)
            if self._stop_event.is_set():
                break

            command = self._effective_command()
            try:
                ok = self.client.send_control(
                    command.target_angle_deg,
                    command.target_gz_dps,
                    command.motorR_target_velocity,
                    command.motorL_target_velocity,
                    enable=command.enable,
                    laser_on=command.laser_on,
                )
                error = None if ok else "串口未连接或写入失败"
            except (OSError, RuntimeError, GimbalCommError) as exc:
                ok = False
                error = str(exc)
            with self._state_lock:
                self._last_sent = command
                self._last_sent_monotonic = time.monotonic()
                self._last_send_ok = bool(ok)
                self._last_send_error = error
                self._send_count += 1
                if not ok:
                    self._failed_send_count += 1
            next_tick = max(next_tick + period, time.monotonic())

    @staticmethod
    def _command_payload(command: QueuedControl | None, now: float) -> dict[str, Any] | None:
        if command is None:
            return None
        return {
            "target_angle_deg": round(command.target_angle_deg, 4),
            "target_gz_dps": round(command.target_gz_dps, 4),
            "motorR_target_velocity": command.motorR_target_velocity,
            "motorL_target_velocity": command.motorL_target_velocity,
            "enable": command.enable,
            "laser_on": command.laser_on,
            "source": command.source,
            "age_ms": round(max(0.0, now - command.submitted_monotonic) * 1000.0, 1),
        }

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        link = self.client.get_link_status()
        telemetry = self.client.latest_telemetry
        fault = self.client.latest_fault
        with self._state_lock:
            latest = self._command_payload(self._latest_command, now)
            sent = self._command_payload(self._last_sent, now)
            last_sent_age = None if self._last_sent_monotonic is None else round(
                max(0.0, now - self._last_sent_monotonic) * 1000.0, 1
            )
            result: dict[str, Any] = {
                "running": self.running,
                "port": getattr(getattr(self.client, "config", None), "port", default_serial_port()),
                "baudrate": getattr(getattr(self.client, "config", None), "baudrate", 115200),
                "state": link.state.value,
                "port_open": link.port_open,
                "connected": link.state.value == "connected",
                "estop_latched": self._estop_latched,
                "output_hz": self.settings.output_hz,
                "stale_after_seconds": self.settings.stale_after_seconds,
                "laser_authorized": self.settings.laser_authorized,
                "latest_command": latest,
                "last_sent": sent,
                "last_sent_age_ms": last_sent_age,
                "last_send_ok": self._last_send_ok,
                "last_send_error": self._last_send_error,
                "send_count": self._send_count,
                "failed_send_count": self._failed_send_count,
                "link": {
                    "last_rx_age_seconds": link.last_rx_age_seconds,
                    "last_error": link.last_error,
                    "tx_packets": link.tx_packets,
                    "rx_packets": link.rx_packets,
                    "crc_errors": link.crc_errors,
                    "parse_errors": link.parse_errors,
                    "payload_errors": link.payload_errors,
                    "unknown_commands": link.unknown_commands,
                    "ack_timeouts": link.ack_timeouts,
                    "negative_acks": link.negative_acks,
                    "reconnect_attempts": link.reconnect_attempts,
                    "short_writes": link.short_writes,
                },
                "telemetry": None,
                "fault": None,
            }
        if telemetry is not None:
            result["telemetry"] = {
                "target_angle_deg": telemetry.target_angle_deg,
                "actual_angle_deg": telemetry.actual_angle_deg,
                "target_gz_dps": telemetry.target_gz_dps,
                "actual_gz_dps": telemetry.actual_gz_dps,
                "motorR_target_velocity": telemetry.motorR_target_velocity,
                "motorR_actual_velocity": telemetry.motorR_actual_velocity,
                "motorL_target_velocity": telemetry.motorL_target_velocity,
                "motorL_actual_velocity": telemetry.motorL_actual_velocity,
                "status_flags": telemetry.status_flags,
                "fault_code": telemetry.fault_code,
                "uptime_ms": telemetry.uptime_ms,
                "last_control_sequence": telemetry.last_control_sequence,
                "estop_active": telemetry.estop_active,
                "age_ms": round(max(0.0, now - telemetry.received_monotonic) * 1000.0, 1),
            }
            result["estop_active"] = bool(self._estop_latched or telemetry.estop_active)
        else:
            result["estop_active"] = self._estop_latched
        if fault is not None:
            result["fault"] = asdict(fault)
        return result


def create_blueprint(service: GimbalControlService) -> Blueprint:
    page = Blueprint(
        "gimbal_comm_page",
        __name__,
        url_prefix="/gimbal-comm",
        template_folder="templates",
        static_folder="static",
    )

    def action(callback: Any, success: int = 200) -> Response:
        try:
            return jsonify(callback()), success
        except (GimbalCommError, OSError, RuntimeError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc), "status": service.status()}), 409

    page.add_url_rule("/", "index", lambda: render_template("gimbal_comm/index.html", base_url=page.url_prefix))
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule("/api/health", "health", lambda: jsonify({"ok": True, "running": service.running}))
    page.add_url_rule("/api/start", "start", lambda: action(service.start), methods=["POST"])
    page.add_url_rule("/api/stop", "stop", lambda: action(service.stop), methods=["POST"])
    page.add_url_rule(
        "/api/control",
        "control",
        lambda: action(lambda: service.submit_control(**(request.get_json(silent=True) or {}))),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/estop",
        "estop",
        lambda: action(lambda: service.emergency_stop(wait_ack=True)),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/clear-estop",
        "clear_estop",
        lambda: action(lambda: service.clear_emergency_stop(wait_ack=True)),
        methods=["POST"],
    )
    page.add_url_rule(
        "/api/laser",
        "laser",
        lambda: action(lambda: service.set_laser_authorized(bool((request.get_json(silent=True) or {}).get("authorized", False)))),
        methods=["POST"],
    )
    return page
