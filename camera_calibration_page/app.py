"""基于浏览器的相机标定服务。"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Blueprint, Flask, Response, jsonify, render_template, request, send_file, send_from_directory

from .quality import (
    CalibrationThresholds,
    calibration_quality,
    dataset_quality,
    describe_view,
    find_duplicate_view,
    robust_inlier_indices,
)

ROOT = Path(__file__).resolve().parent
CAPTURE_DIR = ROOT / "data" / "calibration"
OUTPUT_DIR = ROOT / "outputs"
IMAGE_PREFIX = "calibration_"
IMAGE_EXT = ".jpg"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DETECT_WIDTH = 640


@dataclass
class CalibrationSettings:
    pattern_cols: int = 9
    pattern_rows: int = 6
    square_size: float = 25.0
    min_images: int = 10
    width: int = 1280
    height: int = 720
    camera_index: int = 0
    camera_backend: str = "picamera2"
    detect_every: int = 4
    reject_duplicate_views: bool = True
    max_rms_error_px: float = 1.25
    max_mean_error_px: float = 1.0
    max_view_error_px: float = 2.0
    min_grid_coverage: float = 0.25
    min_scale_span: float = 0.08
    min_angle_span_deg: float = 12.0

    @property
    def pattern_size(self) -> tuple[int, int]:
        return self.pattern_cols, self.pattern_rows

    @property
    def quality_thresholds(self) -> CalibrationThresholds:
        return CalibrationThresholds(
            max_rms_error_px=self.max_rms_error_px,
            max_mean_error_px=self.max_mean_error_px,
            max_view_error_px=self.max_view_error_px,
            min_grid_coverage=self.min_grid_coverage,
            min_scale_span=self.min_scale_span,
            min_angle_span_deg=self.min_angle_span_deg,
        )


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def detect_chessboard(
    image: np.ndarray,
    pattern_size: tuple[int, int],
) -> tuple[bool, np.ndarray | None]:
    if image is None or image.size == 0:
        return False, None

    height, width = image.shape[:2]
    scale = min(1.0, DETECT_WIDTH / width)
    if scale < 1.0:
        image = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found or corners is None:
        return False, None

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners / scale


def make_object_points(
    pattern_size: tuple[int, int],
    square_size: float,
) -> np.ndarray:
    cols, rows = pattern_size
    points = np.zeros((rows * cols, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return points * square_size


def reprojection_errors(
    objects: list[np.ndarray],
    images: list[np.ndarray],
    rvecs: tuple[np.ndarray, ...],
    tvecs: tuple[np.ndarray, ...],
    camera: np.ndarray,
    distortion: np.ndarray,
) -> np.ndarray:
    errors = []
    for obj, image, rvec, tvec in zip(objects, images, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera, distortion)
        delta = image.reshape(-1, 2) - projected.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))))
    return np.asarray(errors, dtype=np.float64)


def placeholder(width: int, height: int, text: str) -> np.ndarray:
    image = np.zeros((max(height, 240), max(width, 320), 3), dtype=np.uint8)
    image[:] = (30, 36, 44)
    cv2.putText(image, "Camera calibration", (30, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (225, 232, 238), 2, cv2.LINE_AA)
    cv2.putText(image, text[:70], (30, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 194, 205), 2, cv2.LINE_AA)
    return image


class CameraCalibrationService:
    def __init__(
        self,
        settings: CalibrationSettings | None = None,
        capture_dir: Path = CAPTURE_DIR,
        output_dir: Path = OUTPUT_DIR,
        synthetic: bool = False,
    ) -> None:
        self.settings = settings or CalibrationSettings()
        self.capture_dir = Path(capture_dir)
        self.output_dir = Path(output_dir)
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.result_path = self.output_dir / "calibration_result.npz"
        self.synthetic = synthetic

        self.camera: Any | None = None
        self.active_backend: str | None = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.state_lock = threading.RLock()
        self.frame_condition = threading.Condition()
        self.latest_frame: np.ndarray | None = None
        self.latest_jpeg: bytes | None = None
        self.frame_id = 0
        self.frame_count = 0
        self.found = False
        self.corners: np.ndarray | None = None
        self.camera_error: str | None = None
        self.capture_paths = self.list_captures()
        self.calibration = self.new_calibration()
        self._undistorted_cache: dict[tuple[str, int, int], bytes] = {}
        self._undistorted_cache_lock = threading.RLock()

    @staticmethod
    def new_calibration() -> dict[str, Any]:
        return {
            "status": "idle",
            "message": "等待采集标定图片",
            "valid_images": 0,
            "total_images": 0,
            "rms_error": None,
            "mean_error": None,
            "max_error": None,
            "quality_pass": False,
            "quality_grade": None,
            "quality_issues": [],
            "rejected_images": [],
            "result_path": None,
        }

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def list_captures(self) -> list[Path]:
        return sorted(
            path for path in self.capture_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_TYPES
        )

    def open_camera(self) -> Any | None:
        if self.synthetic:
            return None
        if self.settings.camera_backend == "opencv":
            api = cv2.CAP_V4L2 if os.name != "nt" else cv2.CAP_ANY
            camera = cv2.VideoCapture(self.settings.camera_index, api)
            if not camera.isOpened():
                camera.release()
                self.camera_error = f"无法打开摄像头 {self.settings.camera_index}"
                return None
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
            return camera

        if self.settings.camera_backend != "picamera2":
            self.camera_error = "不支持的摄像头后端"
            return None
        try:
            from picamera2 import Picamera2
            camera = Picamera2()
            config = camera.create_preview_configuration(
                main={"size": (self.settings.width, self.settings.height), "format": "RGB888"}
            )
            camera.configure(config)
            camera.start()
            return camera
        except ImportError:
            self.camera_error = "没有安装 Picamera2"
        except Exception as exc:
            self.camera_error = f"Picamera2 启动失败：{exc}"
        return None

    def start(self) -> None:
        if self.running:
            return
        self.stop_event.clear()
        self.camera_error = None
        self.active_backend = self.settings.camera_backend
        self.camera = self.open_camera()
        self.thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.frame_condition:
            self.frame_condition.notify_all()
        if self.thread and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=2)

        camera, backend = self.camera, self.active_backend
        self.thread = None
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

    def read_frame(self) -> np.ndarray | None:
        if self.camera is None:
            return placeholder(
                self.settings.width,
                self.settings.height,
                self.camera_error or "No camera",
            )
        if self.active_backend == "picamera2":
            rgb = self.camera.capture_array("main")
            return None if rgb is None else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        success, frame = self.camera.read()
        return frame if success else None

    def capture_loop(self) -> None:
        while not self.stop_event.is_set():
            frame = self.read_frame()
            if frame is None:
                self.camera_error = "摄像头读取失败"
                time.sleep(0.1)
                continue

            self.frame_count += 1
            if self.camera is None or self.frame_count % self.settings.detect_every == 0:
                self.found, self.corners = detect_chessboard(frame, self.settings.pattern_size)
            found, corners = self.found, self.corners
            with self.state_lock:
                self.latest_frame = frame.copy()

            preview = frame.copy()
            if found and corners is not None:
                cv2.drawChessboardCorners(preview, self.settings.pattern_size, corners, True)
                label, color = "Chessboard detected", (64, 205, 120)
            else:
                label, color = "Move full board into view", (64, 110, 235)
            cv2.putText(preview, label, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2, cv2.LINE_AA)
            cv2.putText(preview, f"Saved: {len(self.capture_paths)}  |  Need: {self.settings.min_images}", (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (232, 237, 241), 2, cv2.LINE_AA)
            ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if ok:
                with self.frame_condition:
                    self.latest_jpeg = encoded.tobytes()
                    self.frame_id += 1
                    self.frame_condition.notify_all()
            time.sleep(0.01)

    def frames(self) -> Iterator[bytes]:
        last_id = -1
        while not self.stop_event.is_set():
            with self.frame_condition:
                self.frame_condition.wait_for(
                    lambda: self.frame_id != last_id or self.stop_event.is_set(),
                    timeout=1,
                )
                jpeg, frame_id = self.latest_jpeg, self.frame_id
            if jpeg is None:
                continue
            last_id = frame_id
            yield b"--frame\r\nContent-Type: image/jpeg\r\n" + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n"

    def update_settings(self, data: dict[str, Any]) -> dict[str, Any]:
        def integer(name: str, minimum: int) -> int:
            value = int(data.get(name, getattr(self.settings, name)))
            if value < minimum:
                raise ValueError(f"{name} 必须不小于 {minimum}")
            return value

        backend = str(data.get("camera_backend", self.settings.camera_backend)).lower()
        if backend not in {"opencv", "picamera2"}:
            raise ValueError("camera_backend 必须是 opencv 或 picamera2")
        square_size = float(data.get("square_size", self.settings.square_size))
        if square_size <= 0:
            raise ValueError("square_size 必须大于 0")

        def finite_number(name: str, minimum: float, maximum: float | None = None) -> float:
            value = float(data.get(name, getattr(self.settings, name)))
            if not np.isfinite(value) or value < minimum or (maximum is not None and value > maximum):
                raise ValueError(f"{name} 参数无效")
            return value

        self.settings = CalibrationSettings(
            pattern_cols=integer("pattern_cols", 2),
            pattern_rows=integer("pattern_rows", 2),
            square_size=square_size,
            min_images=integer("min_images", 3),
            width=integer("width", 160),
            height=integer("height", 120),
            camera_index=integer("camera_index", 0),
            camera_backend=backend,
            detect_every=integer("detect_every", 1),
            reject_duplicate_views=_as_bool(
                data.get("reject_duplicate_views"), self.settings.reject_duplicate_views
            ),
            max_rms_error_px=finite_number("max_rms_error_px", 0.01),
            max_mean_error_px=finite_number("max_mean_error_px", 0.01),
            max_view_error_px=finite_number("max_view_error_px", 0.01),
            min_grid_coverage=finite_number("min_grid_coverage", 0.0, 1.0),
            min_scale_span=finite_number("min_scale_span", 0.0, 1.0),
            min_angle_span_deg=finite_number("min_angle_span_deg", 0.0, 180.0),
        )
        self.settings.quality_thresholds.validate()
        self.found, self.corners = False, None
        return asdict(self.settings)

    def save_frame(self) -> dict[str, Any]:
        with self.state_lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
        if frame is None:
            raise RuntimeError("尚未获取到摄像头画面")
        found, corners = detect_chessboard(frame, self.settings.pattern_size)
        self.found, self.corners = found, corners
        if not found:
            raise ValueError("当前画面没有检测到完整棋盘格")

        if self.settings.reject_duplicate_views and corners is not None:
            image_size = (int(frame.shape[1]), int(frame.shape[0]))
            candidate = describe_view(corners, image_size, self.settings.pattern_size, name="current")
            existing = []
            for capture in self.capture_paths:
                saved = cv2.imread(str(capture), cv2.IMREAD_COLOR)
                if saved is None or (saved.shape[1], saved.shape[0]) != image_size:
                    continue
                saved_found, saved_corners = detect_chessboard(saved, self.settings.pattern_size)
                if saved_found and saved_corners is not None:
                    existing.append(
                        describe_view(saved_corners, image_size, self.settings.pattern_size, name=capture.name)
                    )
            duplicate = find_duplicate_view(candidate, existing)
            if duplicate is not None:
                raise ValueError(
                    f"当前姿态与 {duplicate.name} 过于相似；请改变棋盘位置、距离或旋转角度后再采集"
                )

        numbers = []
        for path in self.capture_dir.glob(f"{IMAGE_PREFIX}*{IMAGE_EXT}"):
            match = re.fullmatch(rf"{re.escape(IMAGE_PREFIX)}(\d+){re.escape(IMAGE_EXT)}", path.name)
            if match:
                numbers.append(int(match.group(1)))
        path = self.capture_dir / f"{IMAGE_PREFIX}{max(numbers, default=0) + 1:03d}{IMAGE_EXT}"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError("保存图片失败")
        self.capture_paths = self.list_captures()
        self._clear_undistorted_cache()
        return {"name": path.name, "count": len(self.capture_paths)}

    def _clear_undistorted_cache(self) -> None:
        with self._undistorted_cache_lock:
            self._undistorted_cache.clear()

    def _capture_path(self, name: str) -> Path:
        if not re.fullmatch(rf"{re.escape(IMAGE_PREFIX)}\d+{re.escape(IMAGE_EXT)}", name):
            raise ValueError("invalid capture name")
        path = self.capture_dir / name
        if not path.is_file():
            raise ValueError("capture does not exist")
        return path

    def undistorted_capture(self, name: str) -> bytes:
        path = self._capture_path(name)
        if not self.result_path.is_file():
            raise ValueError("calibration result is not available")

        cache_key = (name, path.stat().st_mtime_ns, self.result_path.stat().st_mtime_ns)
        with self._undistorted_cache_lock:
            cached = self._undistorted_cache.get(cache_key)
        if cached is not None:
            return cached

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("unable to read capture")
        try:
            with np.load(self.result_path, allow_pickle=False) as data:
                camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
                distortion = np.asarray(data["dist_coeffs"], dtype=np.float64)
                calibration_size = tuple(
                    int(value) for value in np.asarray(data["image_size"]).reshape(-1)
                )
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError("unable to read calibration parameters") from exc

        height, width = image.shape[:2]
        if len(calibration_size) >= 2:
            calibration_width, calibration_height = calibration_size[:2]
            if calibration_width > 0 and calibration_height > 0 and (
                calibration_width != width or calibration_height != height
            ):
                scale_x = width / calibration_width
                scale_y = height / calibration_height
                camera_matrix = camera_matrix.copy()
                camera_matrix[0, 0] *= scale_x
                camera_matrix[1, 1] *= scale_y
                camera_matrix[0, 2] *= scale_x
                camera_matrix[1, 2] *= scale_y

        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
            camera_matrix,
            distortion,
            (width, height),
            0.0,
            (width, height),
        )
        map_x, map_y = cv2.initUndistortRectifyMap(
            camera_matrix,
            distortion,
            None,
            new_camera_matrix,
            (width, height),
            cv2.CV_16SC2,
        )
        corrected = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
        ok, encoded = cv2.imencode(".jpg", corrected, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("unable to encode undistorted capture")
        output = encoded.tobytes()
        with self._undistorted_cache_lock:
            self._undistorted_cache[cache_key] = output
        return output

    def delete_last(self) -> dict[str, Any]:
        if not self.capture_paths:
            raise ValueError("没有可撤销的图片")
        return self.delete_capture(self.capture_paths[-1].name)

    def delete_capture(self, name: str) -> dict[str, Any]:
        if not re.fullmatch(rf"{re.escape(IMAGE_PREFIX)}\d+{re.escape(IMAGE_EXT)}", name):
            raise ValueError("图片名称无效")
        path = self.capture_dir / name
        if not path.is_file():
            raise ValueError("图片不存在")
        path.unlink()
        self.capture_paths = self.list_captures()
        self._clear_undistorted_cache()
        return {"deleted": name, "count": len(self.capture_paths)}

    def clear_captures(self) -> dict[str, Any]:
        count = len(self.capture_paths)
        for path in self.capture_paths:
            path.unlink(missing_ok=True)
        self.capture_paths = []
        self._clear_undistorted_cache()
        return {"deleted": count, "count": 0}

    def start_calibration(self) -> None:
        if self.calibration["status"] == "running":
            raise RuntimeError("标定正在进行中")
        self.calibration = self.new_calibration()
        self.calibration["status"] = "running"
        self.calibration["message"] = "正在检测角点并计算内参"
        threading.Thread(target=self.calibration_worker, daemon=True).start()

    def calibration_worker(self) -> None:
        try:
            result = self.run_calibration()
            self.calibration.update(status="complete", **result)
        except Exception as exc:
            self.calibration.update(status="error", message=str(exc))

    def run_calibration(self) -> dict[str, Any]:
        settings = self.settings
        paths = list(self.capture_paths)
        if len(paths) < settings.min_images:
            raise ValueError(f"至少需要 {settings.min_images} 张图片，当前只有 {len(paths)} 张")

        template = make_object_points(settings.pattern_size, settings.square_size)
        objects, images, valid_paths, descriptors = [], [], [], []
        image_size = None
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                continue
            size = (image.shape[1], image.shape[0])
            if image_size is None:
                image_size = size
            if size != image_size:
                continue
            found, corners = detect_chessboard(image, settings.pattern_size)
            if found and corners is not None:
                objects.append(template.copy())
                images.append(corners)
                valid_paths.append(str(path.resolve()))
                descriptors.append(
                    describe_view(corners, size, settings.pattern_size, name=path.name)
                )
            self.calibration["valid_images"] = len(valid_paths)
            self.calibration["total_images"] = len(paths)

        if image_size is None:
            raise ValueError("没有可读取的标定图片")
        if len(objects) < settings.min_images:
            raise ValueError(f"仅有 {len(objects)} 张图片检测到完整棋盘格，至少需要 {settings.min_images} 张")

        active = np.arange(len(objects), dtype=np.intp)
        rejected: set[int] = set()
        outlier_threshold = settings.max_view_error_px
        rms = 0.0
        camera = distortion = None
        rvecs = tvecs = ()
        errors = np.empty(0, dtype=np.float64)
        for _ in range(3):
            selected_objects = [objects[int(index)] for index in active]
            selected_images = [images[int(index)] for index in active]
            rms, camera, distortion, rvecs, tvecs = cv2.calibrateCamera(
                selected_objects, selected_images, image_size, None, None
            )
            errors = reprojection_errors(
                selected_objects, selected_images, rvecs, tvecs, camera, distortion
            )
            keep_local, rejected_local, outlier_threshold = robust_inlier_indices(
                errors,
                minimum_count=settings.min_images,
                max_view_error_px=settings.max_view_error_px,
            )
            if not len(rejected_local):
                break
            rejected.update(int(active[int(index)]) for index in rejected_local)
            next_active = active[keep_local]
            if np.array_equal(next_active, active):
                break
            active = next_active

        selected_objects = [objects[int(index)] for index in active]
        selected_images = [images[int(index)] for index in active]
        rms, camera, distortion, rvecs, tvecs = cv2.calibrateCamera(
            selected_objects, selected_images, image_size, None, None
        )
        errors = reprojection_errors(
            selected_objects, selected_images, rvecs, tvecs, camera, distortion
        )
        selected_paths = [valid_paths[int(index)] for index in active]
        selected_descriptors = [descriptors[int(index)] for index in active]
        rejected_paths = [valid_paths[index] for index in sorted(rejected)]
        diversity = dataset_quality(selected_descriptors, settings.quality_thresholds)
        quality = calibration_quality(
            rms_error=float(rms),
            errors=errors,
            dataset=diversity,
            thresholds=settings.quality_thresholds,
        )
        np.savez_compressed(
            self.result_path,
            camera_matrix=np.asarray(camera, dtype=np.float64),
            dist_coeffs=np.asarray(distortion, dtype=np.float64),
            image_size=np.asarray(image_size, dtype=np.int32),
            rms_error=np.asarray(rms, dtype=np.float64),
            mean_reprojection_error=np.asarray(np.mean(errors), dtype=np.float64),
            max_reprojection_error=np.asarray(np.max(errors), dtype=np.float64),
            per_image_errors=errors,
            object_points=np.asarray(selected_objects, dtype=np.float32),
            image_points=np.asarray(selected_images, dtype=np.float32),
            rvecs=np.asarray(rvecs, dtype=np.float64),
            tvecs=np.asarray(tvecs, dtype=np.float64),
            image_paths=np.asarray(selected_paths, dtype=np.str_),
            rejected_image_paths=np.asarray(rejected_paths, dtype=np.str_),
            pattern_size=np.asarray(settings.pattern_size, dtype=np.int32),
            square_size=np.asarray(settings.square_size, dtype=np.float64),
            quality_pass=np.asarray(bool(quality["passed"]), dtype=np.bool_),
            quality_grade=np.asarray(str(quality["grade"]), dtype=np.str_),
            quality_score=np.asarray(float(quality["score"]), dtype=np.float64),
            quality_issues=np.asarray(quality["issues"], dtype=np.str_),
            quality_report_json=np.asarray(json.dumps(quality, ensure_ascii=False), dtype=np.str_),
            outlier_threshold_px=np.asarray(outlier_threshold, dtype=np.float64),
        )
        return {
            "message": "标定完成，质量检查通过" if quality["passed"] else "标定已计算，但质量检查未通过，禁止用于控制",
            "valid_images": len(selected_paths),
            "total_images": len(paths),
            "rms_error": float(rms),
            "mean_error": float(np.mean(errors)),
            "max_error": float(np.max(errors)),
            "quality_pass": bool(quality["passed"]),
            "quality_grade": quality["grade"],
            "quality_issues": quality["issues"],
            "quality": quality,
            "rejected_images": [Path(path).name for path in rejected_paths],
            "result_path": self.result_path.name,
        }

    def result(self) -> dict[str, Any] | None:
        if not self.capture_paths and self.calibration["status"] != "complete":
            return None
        if not self.result_path.exists():
            return None
        try:
            with np.load(self.result_path, allow_pickle=False) as data:
                quality_report = None
                if "quality_report_json" in data.files:
                    quality_report = json.loads(str(np.asarray(data["quality_report_json"]).item()))
                return {
                    "result_path": self.result_path.name,
                    "camera_matrix": np.asarray(data["camera_matrix"]).round(6).tolist(),
                    "dist_coeffs": np.asarray(data["dist_coeffs"]).reshape(-1).round(6).tolist(),
                    "image_size": np.asarray(data["image_size"]).tolist(),
                    "rms_error": float(data["rms_error"]),
                    "mean_error": float(data["mean_reprojection_error"]),
                    "max_error": float(data["max_reprojection_error"]),
                    "per_image_errors": np.asarray(data["per_image_errors"]).round(5).tolist(),
                    "quality_pass": bool(np.asarray(data["quality_pass"]).item()) if "quality_pass" in data.files else False,
                    "quality_grade": str(np.asarray(data["quality_grade"]).item()) if "quality_grade" in data.files else "unknown",
                    "quality": quality_report,
                    "rejected_images": (
                        [Path(str(value)).name for value in np.asarray(data["rejected_image_paths"]).reshape(-1)]
                        if "rejected_image_paths" in data.files else []
                    ),
                }
        except (KeyError, ValueError, OSError) as exc:
            return {"error": f"无法读取标定结果：{exc}"}

    def status(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "camera_available": self.camera is not None,
            "camera_error": self.camera_error,
            "frame_ready": self.latest_frame is not None,
            "corners_detected": self.found,
            "capture_count": len(self.capture_paths),
            "captures": [path.name for path in self.capture_paths],
            "settings": asdict(self.settings),
            "calibration": self.calibration,
            "undistortion_available": self.result_path.is_file(),
            "result": self.result(),
        }


def create_blueprint(service: CameraCalibrationService | None = None) -> Blueprint:
    service = service or CameraCalibrationService()
    page = Blueprint(
        "camera_calibration",
        __name__,
        url_prefix="/camera-calibration",
        template_folder="templates",
        static_folder="static",
    )

    @page.get("/")
    def index() -> str:
        return render_template("index.html", base_url=page.url_prefix)

    @page.get("/video_feed")
    def video_feed() -> Response:
        return Response(service.frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @page.get("/api/status")
    def status() -> Response:
        return jsonify(service.status())

    @page.get("/api/health")
    def health() -> Response:
        state = service.status()
        return jsonify({"ok": True, "running": state["running"], "frame_ready": state["frame_ready"]})

    @page.post("/api/camera/start")
    def start_camera() -> Response:
        service.start()
        return jsonify(service.status())

    @page.post("/api/camera/stop")
    def stop_camera() -> Response:
        service.stop()
        return jsonify(service.status())

    @page.post("/api/settings")
    def update_settings() -> Response:
        try:
            return jsonify({"settings": service.update_settings(request.get_json(silent=True) or {})})
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @page.post("/api/capture")
    def capture() -> Response:
        try:
            return jsonify(service.save_frame()), 201
        except (RuntimeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 409

    @page.delete("/api/captures/last")
    def delete_last() -> Response:
        try:
            return jsonify(service.delete_last())
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

    @page.delete("/api/captures/<name>")
    def delete_capture(name: str) -> Response:
        try:
            return jsonify(service.delete_capture(name))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

    @page.post("/api/captures/clear")
    def clear_captures() -> Response:
        return jsonify(service.clear_captures())

    @page.get("/captures/<path:name>")
    def capture_file(name: str) -> Response:
        return send_from_directory(service.capture_dir, name)

    @page.get("/undistorted/<path:name>")
    def undistorted_file(name: str) -> Response:
        try:
            image = service.undistorted_capture(name)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404
        return send_file(
            BytesIO(image),
            mimetype="image/jpeg",
            download_name=f"undistorted_{Path(name).name}",
        )

    @page.post("/api/calibrate")
    def calibrate() -> Response:
        try:
            service.start_calibration()
            return jsonify({"status": "running"}), 202
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409

    @page.get("/api/calibration/download")
    def download_calibration() -> Response:
        if not service.result_path.exists():
            return jsonify({"error": "尚未生成标定结果"}), 404
        return send_file(service.result_path, as_attachment=True, download_name=service.result_path.name)

    return page


def create_app(service: CameraCalibrationService | None = None) -> Flask:
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(service))
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="在浏览器中完成棋盘格相机标定")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-backend", choices=("opencv", "picamera2"), default="picamera2")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--detect-every", type=int, default=4)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.detect_every < 1:
        raise ValueError("--detect-every 必须大于 0")

    settings = CalibrationSettings(
        width=args.width,
        height=args.height,
        camera_index=args.camera_index,
        camera_backend=args.camera_backend,
        detect_every=args.detect_every,
    )
    service = CameraCalibrationService(settings=settings, synthetic=args.synthetic)
    service.start()
    try:
        create_app(service).run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        service.stop()


if __name__ == "__main__":
    main()
