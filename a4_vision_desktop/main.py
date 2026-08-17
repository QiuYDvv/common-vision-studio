from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .camera import CameraReader
from .config import PROFILE_DIR, AppConfig, GimbalConfig
from .gimbal import GimbalOutput
from .pipeline import A4VisionPipeline, FrameResult


def _fit(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), (28, 32, 38), dtype=np.uint8)
    top = (height - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def _label(image: np.ndarray, text: str) -> np.ndarray:
    output = image.copy()
    cv2.rectangle(output, (0, 0), (min(output.shape[1], 420), 34), (22, 26, 30), -1)
    cv2.putText(output, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 245), 2, cv2.LINE_AA)
    return output


def _display(result: FrameResult, gimbal: GimbalOutput) -> np.ndarray:
    tile_size = (640, 360)
    mask = result.mask if result.mask is not None else np.zeros(result.preprocessed_frame.shape[:2], dtype=np.uint8)
    tiles = [
        _label(_fit(result.undistorted_frame, tile_size), "undistorted"),
        _label(_fit(result.preprocessed_frame, tile_size), "preprocessed"),
        _label(_fit(mask, tile_size), "target mask"),
        _label(_fit(result.overlay_frame, tile_size), "aiming result"),
    ]
    top = np.hstack((tiles[0], tiles[1]))
    bottom = np.hstack((tiles[2], tiles[3]))
    output = np.vstack((top, bottom))
    calibration = "ok" if result.calibration_valid else "invalid"
    status = f"calibration={calibration} process={result.processing_ms:.1f}ms {gimbal.status_text()} | q/Esc quit, e estop"
    cv2.rectangle(output, (0, output.shape[0] - 34), (output.shape[1], output.shape[0]), (22, 26, 30), -1)
    cv2.putText(output, status[:150], (10, output.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 240, 245), 2, cv2.LINE_AA)
    return output


def _error_frame(frame: np.ndarray, message: str) -> FrameResult:
    output = frame.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 52), (20, 20, 20), -1)
    cv2.putText(output, message[:150], (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 180, 255), 2, cv2.LINE_AA)
    return FrameResult(frame, frame, frame, None, output, None, False, None, 0.0, message)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="桌面版 A4 目标靶视觉模板")
    parser.add_argument("--camera-backend", choices=("opencv", "picamera2"), default="opencv")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--calibration", type=Path, default=PROFILE_DIR / "camera_calibration.npz")
    parser.add_argument("--laser-reference", type=Path, default=PROFILE_DIR / "laser_reference.json")
    parser.add_argument("--mode", choices=("center", "ring_time"), default="center")
    parser.add_argument("--laser-detection", action="store_true")
    parser.add_argument("--allow-reference-fallback", action="store_true")
    parser.add_argument("--allow-uncalibrated-control", action="store_true")
    parser.add_argument("--enable-gimbal", action="store_true")
    parser.add_argument("--port", default=None)
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--angle-scale-deg", type=float, default=1.0)
    parser.add_argument("--gz-scale-dps", type=float, default=1.0)
    parser.add_argument("--motor-r-target-velocity", type=int, default=0)
    parser.add_argument("--motor-l-target-velocity", type=int, default=0)
    parser.add_argument("--authorize-laser", action="store_true")
    parser.add_argument("--laser-on", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    return parser


def _config(args: argparse.Namespace) -> AppConfig:
    gimbal = GimbalConfig(
        enabled=args.enable_gimbal,
        port=args.port or GimbalConfig().port,
        baudrate=args.baudrate,
        angle_scale_deg=args.angle_scale_deg,
        gz_scale_dps=args.gz_scale_dps,
        motor_r_target_velocity=args.motor_r_target_velocity,
        motor_l_target_velocity=args.motor_l_target_velocity,
        laser_authorized=args.authorize_laser,
        laser_on=args.laser_on,
    )
    config = AppConfig(
        gimbal=gimbal,
        calibration_path=args.calibration,
        laser_reference_path=args.laser_reference,
        mode=args.mode,
        laser_detection_enabled=args.laser_detection,
        allow_reference_fallback=args.allow_reference_fallback,
        allow_uncalibrated_control=args.allow_uncalibrated_control,
    )
    config.camera.backend = args.camera_backend
    config.camera.index = args.camera_index
    config.camera.width = args.width
    config.camera.height = args.height
    config.camera.fps = args.fps
    config.validate()
    return config


def main() -> None:
    args = _parser().parse_args()
    config = _config(args)
    camera = CameraReader(config.camera, synthetic=args.synthetic)
    pipeline = A4VisionPipeline(config)
    gimbal = GimbalOutput(config.gimbal)
    try:
        camera.open()
        if config.gimbal.enabled and not gimbal.start():
            print("警告：未收到云台遥测，串口控制保持禁用。")
        while True:
            frame = camera.read()
            if frame is None:
                if not args.no_display:
                    cv2.waitKey(20)
                continue
            try:
                result = pipeline.process(frame, now=time.monotonic())
            except Exception as exc:
                result = _error_frame(frame, f"pipeline error: {exc}")
            gimbal.send(result.vision)
            if not args.no_display:
                cv2.imshow("A4 Vision Desktop", _display(result, gimbal))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("e"):
                    gimbal.emergency_stop()
            elif result.error:
                print(result.error)
    except KeyboardInterrupt:
        pass
    finally:
        gimbal.close()
        camera.close()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
