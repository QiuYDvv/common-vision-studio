from __future__ import annotations

import unittest

from gimbal_comm.crc16 import crc16_ccitt_false
from gimbal_comm.models import Command
from gimbal_comm.protocol import Packet, PacketCodec, PacketParser


class ProtocolTests(unittest.TestCase):
    def test_new_payload_sizes(self) -> None:
        self.assertEqual(PacketCodec.CONTROL_STRUCT.size, 13)
        self.assertEqual(PacketCodec.TELEMETRY_STRUCT.size, 33)

    def test_crc_known_vector(self) -> None:
        self.assertEqual(
            crc16_ccitt_false(b"123456789"),
            0x29B1,
        )

    def test_fragmented_packet_round_trip(self) -> None:
        original = Packet(
            version=1,
            command=int(Command.CONTROL_SETPOINT),
            flags=0,
            sequence=123,
            payload=PacketCodec.pack_control(
                12.34,
                -5.67,
                50,
                -50,
                enable=True,
                laser_on=False,
            ),
        )

        encoded = PacketCodec.encode(original)
        parser = PacketParser()
        output = []

        for byte in encoded:
            output.extend(parser.feed(bytes([byte])))

        self.assertEqual(len(output), 1)
        decoded = output[0]
        self.assertEqual(decoded.sequence, 123)
        self.assertEqual(decoded.command, int(Command.CONTROL_SETPOINT))

        angle, gz, motor_r, motor_l, enable, laser = PacketCodec.unpack_control(decoded.payload)
        self.assertAlmostEqual(angle, 12.34, places=2)
        self.assertAlmostEqual(gz, -5.67, places=2)
        self.assertEqual(motor_r, 50)
        self.assertEqual(motor_l, -50)
        self.assertTrue(enable)
        self.assertFalse(laser)

    def test_crc_error_then_resynchronization(self) -> None:
        bad = bytearray(
            PacketCodec.encode(
                Packet(1, int(Command.HEARTBEAT), 0, 1, b"abcd")
            )
        )
        bad[-1] ^= 0xFF

        good = PacketCodec.encode(
            Packet(1, int(Command.REQUEST_TELEMETRY), 0, 2, b"")
        )

        parser = PacketParser()
        packets = parser.feed(bytes(bad) + good)

        self.assertEqual(parser.crc_errors, 1)
        self.assertEqual(len(packets), 1)
        self.assertEqual(packets[0].sequence, 2)

    def test_multiple_packets_in_one_read(self) -> None:
        data = b"".join(
            PacketCodec.encode(Packet(1, int(Command.HEARTBEAT), 0, seq, b""))
            for seq in (1, 2, 3)
        )

        packets = PacketParser().feed(data)
        self.assertEqual([item.sequence for item in packets], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
