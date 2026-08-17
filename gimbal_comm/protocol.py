from __future__ import annotations

import struct
from dataclasses import dataclass

from .crc16 import crc16_ccitt_false
from .models import Command, PacketFlag

__all__ = ["Command", "Packet", "PacketCodec", "PacketFlag", "PacketParser"]

SOF = b"\xAA\x55"
HEADER_STRUCT = struct.Struct("<BBBHH")
CRC_STRUCT = struct.Struct("<H")

# HEADER_STRUCT字段：version, command, flags, sequence, payload_length


@dataclass(frozen=True, slots=True)
class Packet:
    version: int
    command: int
    flags: int
    sequence: int
    payload: bytes


class PacketCodec:
    """协议帧编码和业务载荷编解码。"""

    CONTROL_STRUCT = struct.Struct("<iihhB")
    HEARTBEAT_STRUCT = struct.Struct("<I")
    ACK_STRUCT = struct.Struct("<HB")
    TELEMETRY_STRUCT = struct.Struct("<iiiihhhhHBIH")
    FAULT_STRUCT = struct.Struct("<HBI")

    @staticmethod
    def encode(packet: Packet) -> bytes:
        payload = bytes(packet.payload)
        header = HEADER_STRUCT.pack(
            packet.version & 0xFF,
            packet.command & 0xFF,
            packet.flags & 0xFF,
            packet.sequence & 0xFFFF,
            len(payload),
        )
        crc = crc16_ccitt_false(header + payload)
        return SOF + header + payload + CRC_STRUCT.pack(crc)

    @staticmethod
    def pack_control(
        target_angle_deg: float,
        target_gz_dps: float,
        motorR_target_velocity: int,
        motorL_target_velocity: int,
        *,
        enable: bool,
        laser_on: bool,
    ) -> bytes:
        target_angle_centi_deg = int(round(target_angle_deg * 100.0))
        target_gz_centi_dps = int(round(target_gz_dps * 100.0))
        flags = 0
        if enable:
            flags |= 1 << 0
        if laser_on:
            flags |= 1 << 1
        return PacketCodec.CONTROL_STRUCT.pack(
            target_angle_centi_deg,
            target_gz_centi_dps,
            int(motorR_target_velocity),
            int(motorL_target_velocity),
            flags,
        )

    @staticmethod
    def unpack_control(payload: bytes) -> tuple[float, float, int, int, bool, bool]:
        target_angle_centi_deg, target_gz_centi_dps, motor_r, motor_l, flags = (
            PacketCodec.CONTROL_STRUCT.unpack(payload)
        )
        return (
            target_angle_centi_deg / 100.0,
            target_gz_centi_dps / 100.0,
            motor_r,
            motor_l,
            bool(flags & (1 << 0)),
            bool(flags & (1 << 1)),
        )

    @staticmethod
    def pack_heartbeat(host_uptime_ms: int) -> bytes:
        return PacketCodec.HEARTBEAT_STRUCT.pack(host_uptime_ms & 0xFFFFFFFF)

    @staticmethod
    def pack_ack(acknowledged_sequence: int, status: int) -> bytes:
        return PacketCodec.ACK_STRUCT.pack(
            acknowledged_sequence & 0xFFFF,
            status & 0xFF,
        )

    @staticmethod
    def unpack_ack(payload: bytes) -> tuple[int, int]:
        return PacketCodec.ACK_STRUCT.unpack(payload)

    @staticmethod
    def unpack_telemetry(payload: bytes) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int]:
        return PacketCodec.TELEMETRY_STRUCT.unpack(payload)

    @staticmethod
    def unpack_fault(payload: bytes) -> tuple[int, int, int]:
        return PacketCodec.FAULT_STRUCT.unpack(payload)


class PacketParser:
    """
    增量字节流解析器。

    串口read()可能一次只返回半帧，也可能返回多帧；本解析器会缓存数据、
    搜索帧头、检查长度和CRC，并在错误后自动重新同步。
    """

    def __init__(
        self,
        *,
        expected_version: int = 1,
        max_payload_size: int = 128,
    ) -> None:
        self.expected_version = expected_version
        self.max_payload_size = max_payload_size
        self._buffer = bytearray()
        self.crc_errors = 0
        self.parse_errors = 0

    def reset(self) -> None:
        self._buffer.clear()

    def feed(self, data: bytes | bytearray | memoryview) -> list[Packet]:
        if data:
            self._buffer.extend(data)

        packets: list[Packet] = []
        minimum_size = len(SOF) + HEADER_STRUCT.size + CRC_STRUCT.size

        while len(self._buffer) >= minimum_size:
            sof_index = self._buffer.find(SOF)

            if sof_index < 0:
                # 保留最后一个0xAA，防止它是下一次输入帧头的第一字节。
                keep = 1 if self._buffer[-1] == SOF[0] else 0
                if keep:
                    del self._buffer[:-1]
                else:
                    self._buffer.clear()
                self.parse_errors += 1
                break

            if sof_index > 0:
                del self._buffer[:sof_index]
                self.parse_errors += 1

            if len(self._buffer) < minimum_size:
                break

            header_start = len(SOF)
            header_end = header_start + HEADER_STRUCT.size
            header = bytes(self._buffer[header_start:header_end])
            version, command, flags, sequence, payload_length = HEADER_STRUCT.unpack(header)

            if payload_length > self.max_payload_size:
                del self._buffer[0]
                self.parse_errors += 1
                continue

            frame_size = (
                len(SOF)
                + HEADER_STRUCT.size
                + payload_length
                + CRC_STRUCT.size
            )

            if len(self._buffer) < frame_size:
                break

            payload_start = header_end
            payload_end = payload_start + payload_length
            payload = bytes(self._buffer[payload_start:payload_end])
            received_crc = CRC_STRUCT.unpack(
                self._buffer[payload_end:payload_end + CRC_STRUCT.size]
            )[0]
            calculated_crc = crc16_ccitt_false(header + payload)

            if received_crc != calculated_crc:
                del self._buffer[0]
                self.crc_errors += 1
                continue

            del self._buffer[:frame_size]

            if version != self.expected_version:
                self.parse_errors += 1
                continue

            packets.append(
                Packet(
                    version=version,
                    command=command,
                    flags=flags,
                    sequence=sequence,
                    payload=payload,
                )
            )

        return packets
