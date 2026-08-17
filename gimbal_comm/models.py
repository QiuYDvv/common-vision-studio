from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum, IntFlag


class Command(IntEnum):
    """协议命令字。"""

    CONTROL_SETPOINT = 0x01
    HEARTBEAT = 0x02
    EMERGENCY_STOP = 0x03
    CLEAR_EMERGENCY_STOP = 0x04
    REQUEST_TELEMETRY = 0x05

    ACK = 0x80
    TELEMETRY = 0x81
    FAULT = 0x82


class PacketFlag(IntFlag):
    NONE = 0
    ACK_REQUEST = 1 << 0


class ControlFlag(IntFlag):
    NONE = 0
    ENABLE = 1 << 0
    LASER_ON = 1 << 1


class AckStatus(IntEnum):
    OK = 0
    BAD_COMMAND = 1
    BAD_PAYLOAD = 2
    ESTOP_ACTIVE = 3
    BUSY = 4
    INTERNAL_ERROR = 5


class ConnectionState(str, Enum):
    STOPPED = "stopped"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    TIMED_OUT = "timed_out"
    DISCONNECTED = "disconnected"


class DeviceStatusFlag(IntFlag):
    NONE = 0
    ENABLED = 1 << 0
    ESTOP_ACTIVE = 1 << 1
    LASER_ON = 1 << 2
    PAN_LIMIT = 1 << 3
    TILT_LIMIT = 1 << 4
    HEARTBEAT_OK = 1 << 5


@dataclass(frozen=True, slots=True)
class ControlSetpoint:
    """发送给下位机的目标角度、角速度和左右电机目标速度。"""

    target_angle_deg: float
    target_gz_dps: float
    motorR_target_velocity: int
    motorL_target_velocity: int
    enable: bool = True
    laser_on: bool = False


@dataclass(frozen=True, slots=True)
class GimbalTelemetry:
    """下位机返回的目标/实际角度、角速度和电机速度。"""

    target_angle_deg: float
    actual_angle_deg: float
    target_gz_dps: float
    actual_gz_dps: float
    motorR_target_velocity: int
    motorR_actual_velocity: int
    motorL_target_velocity: int
    motorL_actual_velocity: int
    status_flags: int
    fault_code: int
    uptime_ms: int
    last_control_sequence: int
    received_monotonic: float

    @property
    def estop_active(self) -> bool:
        return bool(self.status_flags & int(DeviceStatusFlag.ESTOP_ACTIVE))

    @property
    def enabled(self) -> bool:
        return bool(self.status_flags & int(DeviceStatusFlag.ENABLED))

    @property
    def heartbeat_ok(self) -> bool:
        return bool(self.status_flags & int(DeviceStatusFlag.HEARTBEAT_OK))


@dataclass(frozen=True, slots=True)
class FaultReport:
    code: int
    severity: int
    detail: int
    received_monotonic: float


@dataclass(frozen=True, slots=True)
class LinkStatus:
    state: ConnectionState
    port_open: bool
    last_rx_age_seconds: float | None
    last_error: str | None
    tx_packets: int
    rx_packets: int
    crc_errors: int
    parse_errors: int
    # Added counters are optional at the data-model boundary so callers that
    # construct LinkStatus positionally remain source compatible.
    payload_errors: int = 0
    unknown_commands: int = 0
    ack_timeouts: int = 0
    negative_acks: int = 0
    reconnect_attempts: int = 0
    short_writes: int = 0
