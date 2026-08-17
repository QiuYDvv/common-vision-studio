from __future__ import annotations

import logging
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from session_core.events import SerialEvent, SystemEvent, event_bus

from .config import GimbalCommConfig
from .exceptions import AckTimeoutError, LinkNotConnectedError, NegativeAckError
from .models import (
    AckStatus,
    Command,
    ConnectionState,
    FaultReport,
    GimbalTelemetry,
    LinkStatus,
    PacketFlag,
)
from .protocol import Packet, PacketCodec, PacketParser
from .serial_transport import SerialTransport
from .transport import ByteTransport

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _PendingAck:
    event: threading.Event
    status: int | None = None


class GimbalClient:
    """
    树莓派侧云台通信客户端。

    对视觉层暴露的主要接口：

        start()
        send_control(
            target_angle_deg,
            target_gz_dps,
            motorR_target_velocity,
            motorL_target_velocity,
            enable=True,
            laser_on=False,
        )
        emergency_stop()
        clear_emergency_stop()
        latest_telemetry
        get_link_status()
        stop()

    内部职责：
        - 串口打开和自动重连；
        - 协议封包、CRC和增量解析；
        - 心跳发送；
        - ACK等待；
        - 遥测和故障回调；
        - 链路超时判断。
    """

    def __init__(
        self,
        config: GimbalCommConfig | None = None,
        *,
        transport: ByteTransport | None = None,
    ) -> None:
        self.config = config or GimbalCommConfig()
        self.config.validate()

        self._transport = transport or SerialTransport(self.config)
        self._parser = PacketParser(
            expected_version=self.config.protocol_version,
            max_payload_size=self.config.max_payload_size,
        )

        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._tx_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._sequence_lock = threading.Lock()
        self._pending_lock = threading.Lock()

        self._state = ConnectionState.STOPPED
        self._last_error: str | None = None
        self._last_rx_time: float | None = None
        self._latest_telemetry: GimbalTelemetry | None = None
        self._latest_fault: FaultReport | None = None
        self._sequence = 0
        self._start_monotonic = time.perf_counter()

        self._tx_packets = 0
        self._rx_packets = 0
        self._payload_errors = 0
        self._unknown_commands = 0
        self._ack_timeouts = 0
        self._negative_acks = 0
        self._reconnect_attempts = 0
        self._short_writes = 0
        self._pending_acks: dict[int, _PendingAck] = {}

        self.on_telemetry: Callable[[GimbalTelemetry], None] | None = None
        self.on_fault: Callable[[FaultReport], None] | None = None
        self.on_state_change: Callable[[ConnectionState], None] | None = None

    @property
    def latest_telemetry(self) -> GimbalTelemetry | None:
        with self._state_lock:
            return self._latest_telemetry

    @property
    def latest_fault(self) -> FaultReport | None:
        with self._state_lock:
            return self._latest_fault

    @property
    def port_open(self) -> bool:
        return self._transport.is_open

    @property
    def is_connected(self) -> bool:
        with self._state_lock:
            return self._state == ConnectionState.CONNECTED

    def wait_until_connected(self, timeout_seconds: float = 3.0) -> bool:
        """等待收到下位机有效帧；成功返回True，超时返回False。"""
        deadline = time.perf_counter() + timeout_seconds

        while not self._stop_event.is_set():
            if self.is_connected:
                return True
            if time.perf_counter() >= deadline:
                return False
            time.sleep(0.01)

        return False

    def start(self) -> None:
        """启动后台串口、收包、心跳和重连线程。"""
        with self._state_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return

            self._stop_event.clear()
            self._start_monotonic = time.perf_counter()
            self._set_state_locked(ConnectionState.CONNECTING)

            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="GimbalCommWorker",
                daemon=True,
            )
            self._worker_thread.start()

    def stop(self) -> None:
        """停止客户端；默认先尽力发送急停。"""
        if self.config.estop_on_stop and self._transport.is_open:
            try:
                self.emergency_stop(wait_ack=False)
            except Exception:
                LOGGER.warning("emergency_stop_during_shutdown_failed", exc_info=True)

        self._stop_event.set()
        self._transport.close()

        thread = self._worker_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

        with self._state_lock:
            self._worker_thread = None
            self._set_state_locked(ConnectionState.STOPPED)

        with self._pending_lock:
            for pending in self._pending_acks.values():
                pending.event.set()
            self._pending_acks.clear()

    def send_control(
        self,
        target_angle_deg: float,
        target_gz_dps: float,
        motorR_target_velocity: int,
        motorL_target_velocity: int,
        *,
        enable: bool = True,
        laser_on: bool = False,
    ) -> bool:
        """
        非阻塞发送控制量。

        输入：
            target_angle_deg：目标角度，单位为度。
            target_gz_dps：目标角速度，单位为 dps。
            motorR_target_velocity、motorL_target_velocity：左右电机目标速度。
            enable：是否允许下位机驱动电机。
            laser_on：激光开关请求。

        输出：
            串口已打开且发送成功返回True，否则返回False。

        高频控制帧默认不等待ACK，避免阻塞视觉循环。
        """
        payload = PacketCodec.pack_control(
            target_angle_deg,
            target_gz_dps,
            motorR_target_velocity,
            motorL_target_velocity,
            enable=enable,
            laser_on=laser_on,
        )

        try:
            self._send_packet(
                Command.CONTROL_SETPOINT,
                payload,
                ack_request=False,
            )
            return True
        except (LinkNotConnectedError, OSError, RuntimeError):
            return False

    def send_heartbeat(self) -> bool:
        """立即发送一次心跳。通常由后台线程自动调用。"""
        uptime_ms = int(
            (time.perf_counter() - self._start_monotonic) * 1000.0
        ) & 0xFFFFFFFF

        try:
            self._send_packet(
                Command.HEARTBEAT,
                PacketCodec.pack_heartbeat(uptime_ms),
                ack_request=False,
            )
            return True
        except (LinkNotConnectedError, OSError, RuntimeError):
            return False

    def request_telemetry(self) -> bool:
        """主动请求下位机立即发送一帧遥测。"""
        try:
            self._send_packet(
                Command.REQUEST_TELEMETRY,
                b"",
                ack_request=False,
            )
            return True
        except (LinkNotConnectedError, OSError, RuntimeError):
            return False

    def emergency_stop(self, *, wait_ack: bool = True) -> AckStatus | None:
        """发送急停命令；安全命令默认等待ACK。"""
        return self._send_safety_command(
            Command.EMERGENCY_STOP,
            wait_ack=wait_ack,
        )

    def clear_emergency_stop(self, *, wait_ack: bool = True) -> AckStatus | None:
        """请求下位机清除急停锁存。下位机仍应检查本地安全条件。"""
        return self._send_safety_command(
            Command.CLEAR_EMERGENCY_STOP,
            wait_ack=wait_ack,
        )

    def _send_safety_command(
        self,
        command: Command,
        *,
        wait_ack: bool,
    ) -> AckStatus | None:
        sequence = self._send_packet(
            command,
            b"",
            ack_request=wait_ack,
            register_ack=wait_ack,
        )

        if not wait_ack:
            return None

        return self._wait_for_ack(sequence)

    def _next_sequence(self) -> int:
        with self._sequence_lock:
            self._sequence = (self._sequence + 1) & 0xFFFF
            return self._sequence

    def _send_packet(
        self,
        command: Command,
        payload: bytes,
        *,
        ack_request: bool,
        register_ack: bool = False,
    ) -> int:
        if not self._transport.is_open:
            raise LinkNotConnectedError("串口尚未打开。")

        sequence = self._next_sequence()
        flags = int(PacketFlag.ACK_REQUEST) if ack_request else 0

        pending: _PendingAck | None = None
        if register_ack:
            pending = _PendingAck(event=threading.Event())
            with self._pending_lock:
                self._pending_acks[sequence] = pending

        packet = Packet(
            version=self.config.protocol_version,
            command=int(command),
            flags=flags,
            sequence=sequence,
            payload=payload,
        )

        encoded = PacketCodec.encode(packet)

        try:
            with self._tx_lock:
                written = self._transport.write(encoded)
                if written != len(encoded):
                    with self._state_lock:
                        self._short_writes += 1
                    raise OSError(
                        f"串口短写：期望{len(encoded)}字节，实际{written}字节。"
                    )

            with self._state_lock:
                self._tx_packets += 1

            if event_bus.has_subscribers("serial"):
                event_bus.publish(
                    "serial",
                    SerialEvent(
                        direction="tx",
                        monotonic_ns=time.monotonic_ns(),
                        wall_time_ns=time.time_ns(),
                        data=encoded,
                        port=self.config.port,
                        decoded={
                            "version": packet.version,
                            "command": command.name,
                            "command_id": int(command),
                            "flags": flags,
                            "sequence": sequence,
                            "payload_hex": payload.hex(),
                        },
                    ),
                )

            return sequence
        except Exception:
            if register_ack:
                with self._pending_lock:
                    self._pending_acks.pop(sequence, None)
            raise

    def _wait_for_ack(self, sequence: int) -> AckStatus:
        with self._pending_lock:
            pending = self._pending_acks.get(sequence)

        if pending is None:
            raise AckTimeoutError(f"找不到seq={sequence}的ACK等待对象。")

        received = pending.event.wait(self.config.ack_timeout_seconds)

        with self._pending_lock:
            self._pending_acks.pop(sequence, None)

        if not received or pending.status is None:
            with self._state_lock:
                self._ack_timeouts += 1
            raise AckTimeoutError(f"等待seq={sequence}的ACK超时。")

        if pending.status != int(AckStatus.OK):
            with self._state_lock:
                self._negative_acks += 1
            raise NegativeAckError(sequence, pending.status)

        return AckStatus(pending.status)

    def _worker_loop(self) -> None:
        last_heartbeat_time = 0.0

        while not self._stop_event.is_set():
            if not self._transport.is_open:
                try:
                    with self._state_lock:
                        self._set_state_locked(ConnectionState.CONNECTING)
                        self._reconnect_attempts += 1

                    self._transport.open()
                    self._parser.reset()
                    last_heartbeat_time = 0.0

                    with self._state_lock:
                        self._last_error = None
                        # 打开端口后先视为连接中，收到有效帧后才是CONNECTED。
                        self._set_state_locked(ConnectionState.CONNECTING)
                except Exception as exc:
                    with self._state_lock:
                        self._last_error = str(exc)
                        self._set_state_locked(ConnectionState.DISCONNECTED)

                    if not self.config.reconnect:
                        break

                    self._stop_event.wait(self.config.reconnect_period_seconds)
                    continue

            try:
                now = time.perf_counter()

                if now - last_heartbeat_time >= self.config.heartbeat_period_seconds:
                    self.send_heartbeat()
                    last_heartbeat_time = now

                data = self._transport.read(256)
                if data:
                    if event_bus.has_subscribers("serial"):
                        event_bus.publish(
                            "serial",
                            SerialEvent(
                                direction="rx",
                                monotonic_ns=time.monotonic_ns(),
                                wall_time_ns=time.time_ns(),
                                data=data,
                                port=self.config.port,
                            ),
                        )
                    for packet in self._parser.feed(data):
                        if event_bus.has_subscribers("serial"):
                            try:
                                command_name = Command(packet.command).name
                            except ValueError:
                                command_name = "UNKNOWN"
                            event_bus.publish(
                                "serial",
                                SerialEvent(
                                    direction="rx_packet",
                                    monotonic_ns=time.monotonic_ns(),
                                    wall_time_ns=time.time_ns(),
                                    data=PacketCodec.encode(packet),
                                    port=self.config.port,
                                    decoded={
                                        "version": packet.version,
                                        "command": command_name,
                                        "command_id": packet.command,
                                        "flags": packet.flags,
                                        "sequence": packet.sequence,
                                        "payload_hex": packet.payload.hex(),
                                    },
                                ),
                            )
                        self._handle_packet(packet)

                self._update_timeout_state()

            except (OSError, RuntimeError, TypeError) as exc:
                with self._state_lock:
                    self._last_error = str(exc)
                    self._set_state_locked(ConnectionState.DISCONNECTED)

                self._transport.close()

                if not self.config.reconnect:
                    break

                self._stop_event.wait(self.config.reconnect_period_seconds)

        self._transport.close()

    def _handle_packet(self, packet: Packet) -> None:
        now = time.perf_counter()
        callback_value = None
        callback = None

        try:
            command = Command(packet.command)
        except ValueError:
            with self._state_lock:
                self._unknown_commands += 1
            return

        try:
            if command == Command.ACK:
                if len(packet.payload) != PacketCodec.ACK_STRUCT.size:
                    raise ValueError(
                        f"ACK载荷长度错误：期望{PacketCodec.ACK_STRUCT.size}，"
                        f"实际{len(packet.payload)}"
                    )
                acknowledged_sequence, status = PacketCodec.unpack_ack(packet.payload)
                with self._pending_lock:
                    pending = self._pending_acks.get(acknowledged_sequence)
                    if pending is not None:
                        pending.status = status
                        pending.event.set()
            elif command == Command.TELEMETRY:
                if len(packet.payload) != PacketCodec.TELEMETRY_STRUCT.size:
                    raise ValueError(
                        f"TELEMETRY载荷长度错误：期望{PacketCodec.TELEMETRY_STRUCT.size}，"
                        f"实际{len(packet.payload)}"
                    )
                values = PacketCodec.unpack_telemetry(packet.payload)
                telemetry = GimbalTelemetry(
                    target_angle_deg=values[0] / 100.0,
                    actual_angle_deg=values[1] / 100.0,
                    target_gz_dps=values[2] / 100.0,
                    actual_gz_dps=values[3] / 100.0,
                    motorR_target_velocity=values[4],
                    motorR_actual_velocity=values[5],
                    motorL_target_velocity=values[6],
                    motorL_actual_velocity=values[7],
                    status_flags=values[8],
                    fault_code=values[9],
                    uptime_ms=values[10],
                    last_control_sequence=values[11],
                    received_monotonic=now,
                )

                with self._state_lock:
                    self._latest_telemetry = telemetry
                callback = self.on_telemetry
                callback_value = telemetry
            elif command == Command.FAULT:
                if len(packet.payload) != PacketCodec.FAULT_STRUCT.size:
                    raise ValueError(
                        f"FAULT载荷长度错误：期望{PacketCodec.FAULT_STRUCT.size}，"
                        f"实际{len(packet.payload)}"
                    )
                code, severity, detail = PacketCodec.unpack_fault(packet.payload)
                fault = FaultReport(
                    code=code,
                    severity=severity,
                    detail=detail,
                    received_monotonic=now,
                )

                with self._state_lock:
                    self._latest_fault = fault
                callback = self.on_fault
                callback_value = fault
            else:
                # Host-side client currently has no inbound business payload
                # for the command-only messages. A valid frame is still a
                # successful protocol exchange.
                pass
        except (struct.error, ValueError, TypeError, OverflowError):
            with self._state_lock:
                self._payload_errors += 1
            return

        with self._state_lock:
            self._last_rx_time = now
            self._rx_packets += 1
            self._set_state_locked(ConnectionState.CONNECTED)
        self._safe_callback(callback, callback_value)

    def _update_timeout_state(self) -> None:
        with self._state_lock:
            if self._last_rx_time is None:
                return

            age = time.perf_counter() - self._last_rx_time
            if age > self.config.link_timeout_seconds:
                self._set_state_locked(ConnectionState.TIMED_OUT)

    def get_link_status(self) -> LinkStatus:
        with self._state_lock:
            age = (
                None
                if self._last_rx_time is None
                else max(0.0, time.perf_counter() - self._last_rx_time)
            )

            return LinkStatus(
                state=self._state,
                port_open=self._transport.is_open,
                last_rx_age_seconds=age,
                last_error=self._last_error,
                tx_packets=self._tx_packets,
                rx_packets=self._rx_packets,
                crc_errors=self._parser.crc_errors,
                parse_errors=self._parser.parse_errors,
                payload_errors=self._payload_errors,
                unknown_commands=self._unknown_commands,
                ack_timeouts=self._ack_timeouts,
                negative_acks=self._negative_acks,
                reconnect_attempts=self._reconnect_attempts,
                short_writes=self._short_writes,
            )

    def _set_state_locked(self, state: ConnectionState) -> None:
        if state == self._state:
            return

        self._state = state
        if event_bus.has_subscribers("system"):
            event_bus.publish(
                "system",
                SystemEvent(
                    category="gimbal_link_state",
                    message=state.value,
                    details={"port": self.config.port},
                ),
            )
        callback = self.on_state_change

        if callback is not None:
            # 回调放到独立短线程，避免用户回调阻塞通信线程或造成锁重入。
            threading.Thread(
                target=self._safe_callback,
                args=(callback, state),
                daemon=True,
            ).start()

    @staticmethod
    def _safe_callback(callback, value) -> None:
        if callback is None:
            return
        try:
            callback(value)
        except Exception:
            # 用户回调异常不能终止通信线程。
            LOGGER.warning("gimbal_callback_failed", exc_info=True)

    def __enter__(self) -> GimbalClient:
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.stop()
