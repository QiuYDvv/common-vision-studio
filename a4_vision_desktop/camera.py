from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

from .config import CameraConfig


class CameraReader:
    """桌面模板使用的最小摄像头适配器。"""

    def __init__(self, config: CameraConfig, *, synthetic: bool = False) -> None:
        self.config = config
        self.config.validate()
        self.synthetic = synthetic
        self.camera: Any | None = None
        self.active_backend: str | None = None
        self._synthetic_index = 0

    @property
    def opened(self) -> bool:
        return self.synthetic or self.camera is not None

    def open(self) -> None:
        if self.synthetic or self.camera is not None:
            return
        if self.config.backend == "opencv":
            api = cv2.CAP_V4L2 if os.name != "nt" else cv2.CAP_ANY
            camera = cv2.VideoCapture(self.config.index, api)
            if not camera.isOpened():
                camera.release()
                raise RuntimeError(f"无法打开摄像头 {self.config.index}")
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            camera.set(cv2.CAP_PROP_FPS, self.config.fps)
            self.camera = camera
            self.active_backend = "opencv"
            return

        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError("未安装 Picamera2") from exc

        camera = Picamera2()
        camera.configure(camera.create_video_configuration(
            main={"size": (self.config.width, self.config.height), "format": "RGB888"},
            controls={"FrameRate": self.config.fps},
        ))
        camera.start()
        self.camera = camera
        self.active_backend = "picamera2"

    def read(self) -> np.ndarray | None:
        if self.synthetic:
            return self._synthetic_frame()
        if self.camera is None:
            raise RuntimeError("摄像头尚未打开")
        if self.active_backend == "picamera2":
            rgb = self.camera.capture_array("main")
            return None if rgb is None else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, frame = self.camera.read()
        return frame if ok else None

    def reopen(self) -> None:
        self.close()
        self.open()

    def close(self) -> None:
        camera, backend = self.camera, self.active_backend
        self.camera = None
        self.active_backend = None
        if camera is None:
            return
        if backend == "picamera2":
            try:
                camera.stop()
            finally:
                camera.close()
        else:
            camera.release()

    def _synthetic_frame(self) -> np.ndarray:
        width, height = self.config.width, self.config.height
        frame = np.full((height, width, 3), 235, dtype=np.uint8)
        margin_x = max(40, width // 8)
        margin_y = max(30, height // 8)
        cv2.rectangle(
            frame,
            (margin_x, margin_y),
            (width - margin_x, height - margin_y),
            (25, 25, 25),
            max(8, min(width, height) // 45),
        )
        cv2.putText(
            frame,
            f"SYNTHETIC {self._synthetic_index}",
            (18, height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 80, 80),
            2,
            cv2.LINE_AA,
        )
        self._synthetic_index += 1
        return frame

    def __enter__(self) -> CameraReader:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
