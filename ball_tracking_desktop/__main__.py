"""Run the desktop ball-tracking template."""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .pipeline import DesktopPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Desktop ball tracking pipeline")
    parser.add_argument("--config", default=None)
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--gimbal-port", default=None)
    parser.add_argument("--enable-control", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.camera_index is not None:
        config.camera.index = args.camera_index
    if args.model_path:
        config.model.model_path = args.model_path
    if args.gimbal_port:
        config.control.port = args.gimbal_port
    if args.enable_control:
        config.control.enabled = True
        config.control.dry_run = False
    if args.dry_run:
        config.control.dry_run = True
    if args.synthetic:
        config.camera.synthetic = True
        config.camera.require_calibration = False
    pipeline = DesktopPipeline(config)
    pipeline.run(display=not args.no_display, max_frames=args.max_frames)
    if args.no_display:
        print(json.dumps(pipeline.summary(), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
