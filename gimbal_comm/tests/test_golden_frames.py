from __future__ import annotations

import unittest

from gimbal_comm.models import Command, PacketFlag
from gimbal_comm.protocol import Packet, PacketCodec


class GoldenFrameTests(unittest.TestCase):
    def test_control_frame_matches_c_host_vector(self) -> None:
        packet = Packet(
            version=1,
            command=int(Command.CONTROL_SETPOINT),
            flags=int(PacketFlag.ACK_REQUEST),
            sequence=0x1234,
            payload=PacketCodec.pack_control(
                12.34, -5.67, 50, -50, enable=True, laser_on=True
            ),
        )
        self.assertEqual(
            PacketCodec.encode(packet).hex(),
            "aa5501010134120d00d2040000c9fdffff3200ceff03870d",
        )

    def test_response_and_heartbeat_vectors(self) -> None:
        vectors = [
            (Packet(1, int(Command.HEARTBEAT), 0, 1, PacketCodec.pack_heartbeat(0x01020304)),
             "aa5501020001000400040302015c76"),
            (Packet(1, int(Command.ACK), 0, 2, PacketCodec.pack_ack(0x3344, 3)),
             "aa5501800002000300443303371e"),
            (Packet(1, int(Command.TELEMETRY), 0, 3,
                    PacketCodec.TELEMETRY_STRUCT.pack(
                        1234, -567, -89, 321, 50, 45, -50, -48,
                        0x22, 5, 0x01020304, 0x5566)),
             "aa5501810003002100d2040000c9fdffffa7ffffff4101000032002d00ceffd0ff220005040302016655c455"),
            (Packet(1, int(Command.FAULT), 0, 4, PacketCodec.FAULT_STRUCT.pack(0x1234, 2, 0x01020304)),
             "aa5501820004000700341202040302016fa5"),
        ]
        for packet, expected in vectors:
            self.assertEqual(PacketCodec.encode(packet).hex(), expected)


if __name__ == "__main__":
    unittest.main()
