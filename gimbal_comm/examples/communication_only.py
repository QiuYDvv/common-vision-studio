"""Standalone communication smoke test for the current gimbal protocol."""

from __future__ import annotations

import argparse
import time

from gimbal_comm import GimbalClient, GimbalCommConfig, default_serial_port


def format_telemetry(data) -> str:
    return (
        f"target_angle={data.target_angle_deg:8.2f} deg  "
        f"actual_angle={data.actual_angle_deg:8.2f} deg  "
        f"target_gz={data.target_gz_dps:8.2f} dps  "
        f"actual_gz={data.actual_gz_dps:8.2f} dps  "
        f"MR={data.motorR_actual_velocity:5d}/{data.motorR_target_velocity:5d}  "
        f"ML={data.motorL_actual_velocity:5d}/{data.motorL_target_velocity:5d}  "
        f"flags=0x{data.status_flags:04X}  "
        f"fault={data.fault_code}  "
        f"uptime_ms={data.uptime_ms}  "
        f"last_control_seq={data.last_control_sequence}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="云台串口通信烟测")
    parser.add_argument("--port", default=default_serial_port())
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--clear-estop", action="store_true")
    parser.add_argument("--send-control", action="store_true")
    parser.add_argument("--target-angle-deg", type=float, default=0.0)
    parser.add_argument("--target-gz-dps", type=float, default=0.0)
    parser.add_argument("--motor-r-target-velocity", type=int, default=0)
    parser.add_argument("--motor-l-target-velocity", type=int, default=0)
    parser.add_argument("--enable", action="store_true")
    parser.add_argument("--duration", type=float, default=0.0, help="运行秒数，0 表示持续运行")
    args = parser.parse_args()

    config = GimbalCommConfig(
        port=args.port,
        baudrate=args.baudrate,
        estop_on_stop=True,
    )

    print(f"opening {args.port} @ {args.baudrate}...")
    with GimbalClient(config) as comm:
        comm.on_state_change = lambda state: print("state:", state.value)
        comm.on_telemetry = lambda data: print(format_telemetry(data))
        comm.on_fault = lambda fault: print("fault:", fault)

        if not comm.wait_until_connected(timeout_seconds=5.0):
            raise RuntimeError("未收到下位机遥测，请检查串口、接线和固件协议")

        if args.clear_estop:
            print("clear_estop:", comm.clear_emergency_stop(wait_ack=True))

        started = time.monotonic()
        try:
            while args.duration <= 0 or time.monotonic() - started < args.duration:
                if args.send_control:
                    sent = comm.send_control(
                        target_angle_deg=args.target_angle_deg,
                        target_gz_dps=args.target_gz_dps,
                        motorR_target_velocity=args.motor_r_target_velocity,
                        motorL_target_velocity=args.motor_l_target_velocity,
                        enable=args.enable,
                        laser_on=False,
                    )
                    if not sent:
                        print("control frame was not written")
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("stopped")


if __name__ == "__main__":
    main()
