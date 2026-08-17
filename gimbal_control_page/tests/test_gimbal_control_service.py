from __future__ import annotations

import time

from flask import Flask

from gimbal_comm import GimbalClient, GimbalCommConfig
from gimbal_comm.mock_transport import MockTransport
from gimbal_comm.models import ConnectionState, LinkStatus
from gimbal_comm.protocol import Command, PacketCodec, PacketParser
from gimbal_control_page.app import GimbalControlService, GimbalControlSettings, create_blueprint


def wait_for(predicate, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def test_latest_command_is_sent_and_expires_to_disabled() -> None:
    transport = MockTransport()
    client = GimbalClient(
        GimbalCommConfig(
            port="mock",
            read_timeout_seconds=0.0,
            heartbeat_period_seconds=0.05,
            link_timeout_seconds=0.2,
            reconnect=False,
            estop_on_stop=False,
        ),
        transport=transport,
    )
    service = GimbalControlService(
        client,
        settings=GimbalControlSettings(output_hz=40.0, stale_after_seconds=0.20),
    )
    parser = PacketParser()
    service.start()
    try:
        assert wait_for(lambda: client.port_open)
        service.submit_control(12.34, -5.67, 50, -50, enable=True, source="test")

        controls = []

        def got_enabled() -> bool:
            controls.extend(packet for packet in parser.feed(transport.take_tx()) if packet.command == int(Command.CONTROL_SETPOINT))
            return any(PacketCodec.unpack_control(packet.payload)[2] for packet in controls)

        assert wait_for(got_enabled)
        enabled = [packet for packet in controls if PacketCodec.unpack_control(packet.payload)[2]][-1]
        angle, gz, motor_r, motor_l, enable, laser = PacketCodec.unpack_control(enabled.payload)
        assert (round(angle, 2), round(gz, 2), motor_r, motor_l, enable, laser) == (12.34, -5.67, 50, -50, True, False)

        def got_disabled() -> bool:
            controls.extend(packet for packet in parser.feed(transport.take_tx()) if packet.command == int(Command.CONTROL_SETPOINT))
            return any(not PacketCodec.unpack_control(packet.payload)[2] for packet in controls)

        assert wait_for(got_disabled)
        assert wait_for(lambda: service.status()["last_sent"] is not None and service.status()["last_sent"]["enable"] is False)
    finally:
        service.stop()


class _FakeClient:
    def __init__(self) -> None:
        self.config = GimbalCommConfig(port="fake")
        self.started = False
        self.controls: list[tuple[float, float, int, int, bool, bool]] = []
        self.estops = 0

    @property
    def port_open(self) -> bool:
        return self.started

    @property
    def is_connected(self) -> bool:
        return self.started

    @property
    def latest_telemetry(self):
        return None

    @property
    def latest_fault(self):
        return None

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def send_control(
        self,
        target_angle_deg: float,
        target_gz_dps: float,
        motorR_target_velocity: int,
        motorL_target_velocity: int,
        *,
        enable: bool,
        laser_on: bool,
    ) -> bool:
        self.controls.append((target_angle_deg, target_gz_dps, motorR_target_velocity, motorL_target_velocity, enable, laser_on))
        return self.started

    def emergency_stop(self, *, wait_ack: bool):
        self.estops += 1
        return None

    def clear_emergency_stop(self, *, wait_ack: bool):
        return None

    def get_link_status(self) -> LinkStatus:
        return LinkStatus(ConnectionState.CONNECTED if self.started else ConnectionState.STOPPED, self.started, 0.0, None, 0, 0, 0, 0)


def test_estop_requires_a_new_command_after_clear() -> None:
    fake = _FakeClient()
    service = GimbalControlService(fake, settings=GimbalControlSettings(output_hz=50.0, stale_after_seconds=1.0))
    service.start()
    try:
        service.submit_control(2.0, 1.0, 10, 10, enable=True)
        assert wait_for(lambda: any(item[4] for item in fake.controls))
        service.emergency_stop(wait_ack=False)
        assert wait_for(lambda: fake.controls and fake.controls[-1][4] is False)
        service.clear_emergency_stop(wait_ack=False)
        time.sleep(0.04)
        assert fake.controls[-1][4] is False
        service.submit_control(-3.0, 0.0, -10, 0, enable=True)
        assert wait_for(lambda: fake.controls and fake.controls[-1][4] is True)
    finally:
        service.stop()
    assert fake.estops >= 2


def test_blueprint_exposes_status_and_control_routes() -> None:
    app = Flask(__name__)
    service = GimbalControlService(_FakeClient())
    app.register_blueprint(create_blueprint(service))
    client = app.test_client()

    response = client.get("/gimbal-comm/api/status")
    assert response.status_code == 200
    response = client.post(
        "/gimbal-comm/api/control",
        json={
            "target_angle_deg": 0.1,
            "target_gz_dps": -0.1,
            "motorR_target_velocity": 10,
            "motorL_target_velocity": 10,
            "enable": False,
        },
    )
    assert response.status_code == 200
    assert response.get_json()["latest_command"]["enable"] is False
