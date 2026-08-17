from __future__ import annotations

import os
from dataclasses import dataclass


def default_serial_port() -> str:
    """Return the platform default for the configured development wiring."""
    return "COM3" if os.name == "nt" else "/dev/serial0"


@dataclass(slots=True)
class GimbalCommConfig:
    """串口、心跳、重连和协议配置。"""

    # Windows debug wiring uses COM3; Raspberry Pi GPIO 14/15 maps to serial0.
    port: str = default_serial_port()
    baudrate: int = 115200
    read_timeout_seconds: float = 0.02
    write_timeout_seconds: float = 0.10

    # 后台线程发送心跳的周期。
    heartbeat_period_seconds: float = 0.10

    # 超过该时间没有收到下位机任何有效帧，链路标记为超时。
    link_timeout_seconds: float = 0.50

    # 断线后自动重新打开串口。
    reconnect: bool = True
    reconnect_period_seconds: float = 1.0

    # 安全命令等待ACK的时间。
    ack_timeout_seconds: float = 0.25

    # 停止客户端时是否尽力发送急停。
    estop_on_stop: bool = True

    # 协议限制。
    protocol_version: int = 1
    max_payload_size: int = 128

    def validate(self) -> None:
        if not self.port:
            raise ValueError("port不能为空。")
        if self.baudrate <= 0:
            raise ValueError("baudrate必须大于0。")
        if self.read_timeout_seconds < 0:
            raise ValueError("read_timeout_seconds不能小于0。")
        if self.write_timeout_seconds <= 0:
            raise ValueError("write_timeout_seconds必须大于0。")
        if self.heartbeat_period_seconds <= 0:
            raise ValueError("heartbeat_period_seconds必须大于0。")
        if self.link_timeout_seconds <= self.heartbeat_period_seconds:
            raise ValueError("link_timeout_seconds应大于heartbeat_period_seconds。")
        if self.reconnect_period_seconds <= 0:
            raise ValueError("reconnect_period_seconds必须大于0。")
        if self.ack_timeout_seconds <= 0:
            raise ValueError("ack_timeout_seconds必须大于0。")
        if not 0 <= self.protocol_version <= 255:
            raise ValueError("protocol_version必须在0～255之间。")
        if not 1 <= self.max_payload_size <= 65535:
            raise ValueError("max_payload_size必须在1～65535之间。")
