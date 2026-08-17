"""Minimal current A4 pipeline to gimbal integration example.

This is a smoke-test example. Production use should go through main_page.app,
which owns the shared video source and GimbalControlService safety wrapper.
"""

from __future__ import annotations

import argparse
import time

import cv2

from aiming_target_page.core import AimingMode, AimingVisionConfig, AimingVisionPipeline
from gimbal_comm import GimbalClient, GimbalCommConfig, default_serial_port


def main() -> None:
    parser = argparse.ArgumentParser(description="A4 视觉与云台通信集成烟测")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--port", default=default_serial_port())
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--clear-estop", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--angle-scale-deg", type=float, default=1.0)
    parser.add_argument("--gz-scale-dps", type=float, default=1.0)
    parser.add_argument("--motor-r-target-velocity", type=int, default=0)
    parser.add_argument("--motor-l-target-velocity", type=int, default=0)
    args = parser.parse_args()

    camera = cv2.VideoCapture(args.camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"无法打开摄像头 {args.camera_index}")

    config = AimingVisionConfig()
    config.default_mode = AimingMode.CENTER.value
    config.laser_detector.enabled = False
    pipeline = AimingVisionPipeline(config)
    comm_config = GimbalCommConfig(
        port=args.port,
        baudrate=args.baudrate,
        estop_on_stop=True,
    )

    with GimbalClient(comm_config) as comm:
        if not comm.wait_until_connected(timeout_seconds=5.0):
            camera.release()
            raise RuntimeError("未收到下位机遥测，请检查串口、接线和固件协议")

        if args.clear_estop:
            comm.clear_emergency_stop(wait_ack=True)

        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("摄像头读取失败")

                result = pipeline.process(frame, now=time.monotonic())
                # control_allowed 由目标、标定、单应性和激光条件共同决定。
                comm.send_control(
                    result.control.pan * args.angle_scale_deg,
                    result.control.tilt * args.gz_scale_dps,
                    args.motor_r_target_velocity,
                    args.motor_l_target_velocity,
                    enable=result.control_allowed,
                    laser_on=False,
                )

                if args.show:
                    cv2.imshow("gimbal integration", result.processed_frame)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
        except KeyboardInterrupt:
            pass
        finally:
            camera.release()
            if args.show:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
