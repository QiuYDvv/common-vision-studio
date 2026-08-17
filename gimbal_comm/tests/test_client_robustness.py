from __future__ import annotations

import threading
import time
import unittest

from gimbal_comm import GimbalClient, GimbalCommConfig
from gimbal_comm.exceptions import AckTimeoutError
from gimbal_comm.mock_transport import MockTransport
from gimbal_comm.models import AckStatus, Command, ConnectionState
from gimbal_comm.protocol import Packet, PacketCodec, PacketParser


def wait_for(predicate, timeout: float = 1.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def config(**overrides):
    values = {
        "port": "mock",
        "read_timeout_seconds": 0.0,
        "heartbeat_period_seconds": 0.05,
        "link_timeout_seconds": 0.2,
        "ack_timeout_seconds": 0.08,
        "reconnect": False,
        "estop_on_stop": False,
    }
    values.update(overrides)
    return GimbalCommConfig(**values)


class ShortWriteTransport(MockTransport):
    def write(self, data: bytes) -> int:
        super().write(data[: max(0, len(data) - 1)])
        return max(0, len(data) - 1)


class FailingOpenTransport(MockTransport):
    def open(self) -> None:
        raise OSError("open failed")


class ClientRobustnessTests(unittest.TestCase):
    def test_bad_business_frames_do_not_close_worker(self) -> None:
        transport = MockTransport()
        client = GimbalClient(config(), transport=transport)
        client.start()
        try:
            self.assertTrue(wait_for(lambda: client.port_open))
            bad = PacketCodec.encode(Packet(1, int(Command.TELEMETRY), 0, 10, b"bad"))
            unknown = PacketCodec.encode(Packet(1, 0x44, 0, 11, b""))
            good_payload = PacketCodec.TELEMETRY_STRUCT.pack(
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0
            )
            good = PacketCodec.encode(Packet(1, int(Command.TELEMETRY), 0, 12, good_payload))
            transport.inject_rx(bad + unknown)
            self.assertTrue(wait_for(lambda: client.get_link_status().payload_errors >= 1))
            self.assertEqual(client.get_link_status().unknown_commands, 1)
            self.assertEqual(client.get_link_status().state, ConnectionState.CONNECTING)
            transport.inject_rx(good)
            self.assertTrue(wait_for(lambda: client.latest_telemetry is not None))
            status = client.get_link_status()
            self.assertEqual(status.state, ConnectionState.CONNECTED)
            self.assertEqual(status.rx_packets, 1)
        finally:
            client.stop()

    def test_ack_and_fault_lengths_are_rejected(self) -> None:
        transport = MockTransport()
        client = GimbalClient(config(), transport=transport)
        client.start()
        try:
            self.assertTrue(wait_for(lambda: client.port_open))
            frames = [
                PacketCodec.encode(Packet(1, int(Command.ACK), 0, 1, b"\x01")),
                PacketCodec.encode(Packet(1, int(Command.FAULT), 0, 2, b"\x01\x02")),
            ]
            transport.inject_rx(b"".join(frames))
            self.assertTrue(wait_for(lambda: client.get_link_status().payload_errors >= 2))
            self.assertNotEqual(client.get_link_status().state, ConnectionState.DISCONNECTED)
        finally:
            client.stop()

    def test_nack_and_timeout_counters(self) -> None:
        transport = MockTransport()
        client = GimbalClient(config(), transport=transport)
        client.start()
        try:
            self.assertTrue(wait_for(lambda: client.port_open))
            result: list[BaseException] = []

            def send_estop() -> None:
                try:
                    client.emergency_stop(wait_ack=True)
                except BaseException as exc:
                    result.append(exc)

            thread = threading.Thread(target=send_estop)
            thread.start()
            # Drain until the safety command is visible and acknowledge it.
            request = None
            deadline = time.perf_counter() + 1.0
            parser = PacketParser()
            while time.perf_counter() < deadline and request is None:
                for packet in parser.feed(transport.take_tx()):
                    if packet.command == int(Command.EMERGENCY_STOP):
                        request = packet
                        break
                if request is None:
                    time.sleep(0.005)
            self.assertIsNotNone(request)
            response = Packet(1, int(Command.ACK), 0, 90, PacketCodec.pack_ack(request.sequence, int(AckStatus.BAD_PAYLOAD)))
            transport.inject_rx(PacketCodec.encode(response))
            thread.join(timeout=1.0)
            self.assertFalse(thread.is_alive())
            self.assertEqual(client.get_link_status().negative_acks, 1)

            with self.assertRaises(AckTimeoutError):
                client.clear_emergency_stop(wait_ack=True)
            self.assertGreaterEqual(client.get_link_status().ack_timeouts, 1)
        finally:
            client.stop()

    def test_short_write_and_reconnect_counters(self) -> None:
        transport = ShortWriteTransport()
        client = GimbalClient(config(), transport=transport)
        client.start()
        try:
            self.assertTrue(wait_for(lambda: client.port_open))
            self.assertFalse(client.send_control(0.1, 0.1, 0, 0))
            self.assertGreaterEqual(client.get_link_status().short_writes, 1)
        finally:
            client.stop()

        failing = GimbalClient(config(), transport=FailingOpenTransport())
        failing.start()
        try:
            self.assertTrue(wait_for(lambda: failing.get_link_status().state == ConnectionState.DISCONNECTED))
            self.assertGreaterEqual(failing.get_link_status().reconnect_attempts, 1)
        finally:
            failing.stop()

    def test_sequence_wraps_at_16_bits(self) -> None:
        transport = MockTransport()
        client = GimbalClient(config(), transport=transport)
        client.start()
        try:
            self.assertTrue(wait_for(lambda: client.port_open))
            client._sequence = 0xFFFF
            self.assertTrue(
                client.send_control(0.0, 0.0, 0, 0, enable=False, laser_on=False)
            )
            packets = PacketParser().feed(transport.take_tx())
            self.assertIn(0, [packet.sequence for packet in packets if packet.command == int(Command.CONTROL_SETPOINT)])
        finally:
            client.stop()


if __name__ == "__main__":
    unittest.main()
