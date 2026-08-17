from __future__ import annotations

import time
import unittest

from gimbal_comm import GimbalClient, GimbalCommConfig
from gimbal_comm.mock_transport import MockTransport
from gimbal_comm.models import Command
from gimbal_comm.protocol import PacketCodec, PacketParser


class ClientMockTests(unittest.TestCase):
    def test_nonblocking_control_is_written(self) -> None:
        config = GimbalCommConfig(
            port="mock",
            read_timeout_seconds=0.0,
            write_timeout_seconds=0.1,
            heartbeat_period_seconds=0.05,
            link_timeout_seconds=0.20,
            reconnect=False,
            estop_on_stop=False,
        )
        transport = MockTransport()
        client = GimbalClient(config, transport=transport)
        client.start()

        try:
            deadline = time.perf_counter() + 1.0
            while not client.port_open and time.perf_counter() < deadline:
                time.sleep(0.005)

            self.assertTrue(client.port_open)
            self.assertTrue(
                client.send_control(
                    12.34,
                    -5.67,
                    50,
                    -50,
                    enable=True,
                    laser_on=True,
                )
            )

            time.sleep(0.02)
            packets = PacketParser().feed(transport.take_tx())
            control_packets = [
                item
                for item in packets
                if item.command == int(Command.CONTROL_SETPOINT)
            ]

            self.assertGreaterEqual(len(control_packets), 1)
            angle, gz, motor_r, motor_l, enable, laser = PacketCodec.unpack_control(
                control_packets[-1].payload
            )
            self.assertAlmostEqual(angle, 12.34, places=2)
            self.assertAlmostEqual(gz, -5.67, places=2)
            self.assertEqual(motor_r, 50)
            self.assertEqual(motor_l, -50)
            self.assertTrue(enable)
            self.assertTrue(laser)
        finally:
            client.stop()


if __name__ == "__main__":
    unittest.main()
