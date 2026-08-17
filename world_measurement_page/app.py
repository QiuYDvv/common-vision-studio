"""世界坐标标定、测量和可视化独立页面。"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, render_template, request

from camera_capture_page.app import CameraCaptureService
from video_source_page.core.compat import (
    acquire_video_source,
    freshness,
    release_video_source,
    wait_for_frame,
)
from world_geometry_core import (
    CameraCalibration,
    SpatialMeasurement,
    WorldCalibrationProfile,
    estimate_ground_homography,
    estimate_known_size_range,
    estimate_pose,
    ground_homography_from_extrinsics,
    measure_ground_pixel,
)
from world_geometry_core.pose import PoseMeasurement
from world_geometry_core.visualization import draw_ground_grid, draw_measurement, make_birdseye

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent


@dataclass(slots=True)
class WorldMeasurementSettings:
    camera_calibration_path: str = "camera_calibration_page/outputs/calibration_result.npz"
    profile_path: str = "world_measurement_page/profiles/default.json"
    target_frame: str = "base"
    undistort_preview: bool = False
    grid_enabled: bool = True
    grid_forward_m: float = 3.0
    grid_lateral_m: float = 1.5
    grid_step_m: float = 0.25
    preview_fps: float = 12.0
    jpeg_quality: int = 82


def _bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _finite(value: Any, name: str, minimum: float | None = None, maximum: float | None = None) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} 不能大于 {maximum}")
    return number


def _points(values: Any, dimensions: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or array.size % dimensions:
        raise ValueError(f"{name} 必须是 {dimensions} 维点数组")
    array = array.reshape(-1, dimensions)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 包含非有限值")
    return array


class WorldMeasurementService:
    CONSUMER_ID = "world_measurement"
    MAX_RESULT_AGE_MS = 1000.0

    def __init__(
        self,
        camera_service: CameraCaptureService,
        settings: WorldMeasurementSettings | None = None,
    ) -> None:
        self.camera_service = camera_service
        self.settings = settings or WorldMeasurementSettings()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.state_lock = threading.RLock()
        self.frame_condition = threading.Condition()
        self.profile_lock = threading.RLock()
        self.profile: WorldCalibrationProfile | None = None
        self.profile_error: str | None = None
        self.latest_measurement: SpatialMeasurement | None = None
        self.latest_pose: PoseMeasurement | None = None
        self.latest_jpeg: bytes | None = None
        self.output_frame_id = 0
        self.last_input_frame_id = -1
        self.last_frame_size: tuple[int, int] | None = None
        self.processed_frames = 0
        self.skipped_frames = 0
        self.last_error: str | None = None
        self.processing_timestamps: list[float] = []
        self.last_source_generation: int | None = None
        self.last_result_capture_monotonic: float | None = None
        self.last_source_freshness = freshness(None, self.MAX_RESULT_AGE_MS)
        self._last_preview = 0.0
        self._camera_started_by_measurement = False
        self._load_profile()

    @property
    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def _profile_path(self) -> Path:
        return self._resolve(self.settings.profile_path)

    def _load_profile(self) -> None:
        try:
            profile_path = self._profile_path()
            if profile_path.is_file():
                profile = WorldCalibrationProfile.load(profile_path)
            else:
                profile = WorldCalibrationProfile.from_intrinsics(
                    self._resolve(self.settings.camera_calibration_path), target_frame=self.settings.target_frame,
                )
            error = None
        except (OSError, KeyError, TypeError, ValueError) as exc:
            profile, error = None, str(exc)
        with self.profile_lock:
            self.profile, self.profile_error = profile, error

    def reload_profile(self) -> dict[str, Any]:
        self._load_profile()
        return self.profile_status()

    def _save_profile(self) -> Path:
        with self.profile_lock:
            if self.profile is None:
                raise RuntimeError(self.profile_error or "没有可保存的标定配置")
            return self.profile.save(self._profile_path())

    def _frame_size(self) -> tuple[int, int] | None:
        with self.state_lock:
            return self.last_frame_size

    def profile_status(self) -> dict[str, Any]:
        with self.profile_lock:
            profile, error = self.profile, self.profile_error
            if profile is None:
                return {
                    "available": False, "error": error, "profile_path": str(self._profile_path()),
                    "can_measure_ground": False, "matches_frame": False,
                }
            result = profile.status(self._frame_size())
        result["error"] = error
        result["profile_path"] = str(self._profile_path())
        return result

    def _reset_runtime(self) -> None:
        with self.state_lock:
            self.latest_measurement = None
            self.latest_pose = None
            self.latest_jpeg = None
            self.last_input_frame_id = -1
            self.last_frame_size = None
            self.processed_frames = self.skipped_frames = 0
            self.last_error = None
            self.processing_timestamps.clear()
            self._last_preview = 0.0

    def start(self) -> dict[str, Any]:
        if self.running:
            return self.status()
        self._reset_runtime()
        self.stop_event.clear()
        self._camera_started_by_measurement = acquire_video_source(self.camera_service, self.CONSUMER_ID)
        self.thread = threading.Thread(target=self._process_loop, name="world-measurement", daemon=True)
        self.thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        with self.frame_condition:
            self.frame_condition.notify_all()
        if self.thread and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=3.0)
        self.thread = None
        release_video_source(self.camera_service, self.CONSUMER_ID, self._camera_started_by_measurement)
        self._camera_started_by_measurement = False
        return self.status()

    def close(self) -> None:
        self.stop()

    def update_settings(self, data: dict[str, Any]) -> dict[str, Any]:
        updated = WorldMeasurementSettings(
            camera_calibration_path=str(data.get("camera_calibration_path", self.settings.camera_calibration_path)).strip(),
            profile_path=str(data.get("profile_path", self.settings.profile_path)).strip(),
            target_frame=str(data.get("target_frame", self.settings.target_frame)).strip() or "base",
            undistort_preview=_bool(data.get("undistort_preview"), self.settings.undistort_preview),
            grid_enabled=_bool(data.get("grid_enabled"), self.settings.grid_enabled),
            grid_forward_m=_finite(data.get("grid_forward_m", self.settings.grid_forward_m), "grid_forward_m", 0.2, 20.0),
            grid_lateral_m=_finite(data.get("grid_lateral_m", self.settings.grid_lateral_m), "grid_lateral_m", 0.1, 10.0),
            grid_step_m=_finite(data.get("grid_step_m", self.settings.grid_step_m), "grid_step_m", 0.02, 5.0),
            preview_fps=_finite(data.get("preview_fps", self.settings.preview_fps), "preview_fps", 1.0, 30.0),
            jpeg_quality=int(data.get("jpeg_quality", self.settings.jpeg_quality)),
        )
        if not 1 <= updated.jpeg_quality <= 100:
            raise ValueError("jpeg_quality 必须位于 [1, 100]")
        paths_changed = (
            updated.camera_calibration_path != self.settings.camera_calibration_path
            or updated.profile_path != self.settings.profile_path
            or updated.target_frame != self.settings.target_frame
        )
        self.settings = updated
        if paths_changed:
            self._load_profile()
        with self.state_lock:
            self.latest_measurement = None
        return asdict(self.settings)

    def _camera_for_space(self, profile: WorldCalibrationProfile, pixel_space: str) -> CameraCalibration:
        if pixel_space == "pixel_raw":
            return profile.camera
        if pixel_space != "pixel_rectified":
            raise ValueError("pixel_space 必须是 pixel_raw 或 pixel_rectified")
        return CameraCalibration(
            profile.camera.camera_matrix.copy(), np.zeros_like(profile.camera.dist_coeffs),
            profile.camera.image_size, lens_model="pinhole", quality=profile.camera.quality.copy(),
        )

    def _profile_for_measurement(self) -> WorldCalibrationProfile:
        with self.profile_lock:
            if self.profile is None:
                raise RuntimeError(self.profile_error or "相机标定不可用")
            return self.profile

    def _validate_current_resolution(self, profile: WorldCalibrationProfile) -> None:
        size = self._frame_size()
        if size is not None and not profile.camera.matches_size(size):
            raise RuntimeError(
                f"resolution_mismatch：当前 {size[0]}x{size[1]}，标定 {profile.camera.image_size[0]}x{profile.camera.image_size[1]}"
            )

    def measure_pixel(self, data: dict[str, Any]) -> dict[str, Any]:
        pixel = (_finite(data.get("x"), "x"), _finite(data.get("y"), "y"))
        pixel_space = str(data.get("pixel_space") or ("pixel_rectified" if self.settings.undistort_preview else "pixel_raw"))
        try:
            profile = self._profile_for_measurement()
            self._validate_current_resolution(profile)
            measurement = measure_ground_pixel(
                profile.camera, pixel, pixel_space=pixel_space,
                camera_to_target=profile.camera_to_target, homography=profile.ground_homography,
            )
        except RuntimeError as exc:
            reason = "resolution_mismatch" if str(exc).startswith("resolution_mismatch") else "calibration_missing"
            measurement = SpatialMeasurement.invalid(
                pixel, reason=reason, pixel_space=pixel_space,
                calibration_id=None if self.profile is None else self.profile.camera.calibration_id,
                quality={"detail": str(exc)},
            )
        with self.state_lock:
            self.latest_measurement = measurement
        return measurement.to_dict()

    def estimate_known_size(self, data: dict[str, Any]) -> dict[str, Any]:
        profile = self._profile_for_measurement()
        self._validate_current_resolution(profile)
        bbox = tuple(_finite(value, "bbox") for value in data.get("bbox", []))
        if len(bbox) != 4:
            raise ValueError("bbox 必须包含 x_min、y_min、x_max、y_max")
        pixel_space = str(data.get("pixel_space", "pixel_raw"))
        width = data.get("physical_width_m")
        height = data.get("physical_height_m")
        measurement = estimate_known_size_range(
            profile.camera, bbox, pixel_space=pixel_space,
            physical_width_m=None if width in (None, "", 0) else _finite(width, "physical_width_m", 1e-6),
            physical_height_m=None if height in (None, "", 0) else _finite(height, "physical_height_m", 1e-6),
            camera_to_target=profile.camera_to_target,
        )
        with self.state_lock:
            self.latest_measurement = measurement
        return measurement.to_dict()

    def estimate_target_pose(self, data: dict[str, Any]) -> dict[str, Any]:
        profile = self._profile_for_measurement()
        self._validate_current_resolution(profile)
        pixel_space = str(data.get("pixel_space", "pixel_raw"))
        camera = self._camera_for_space(profile, pixel_space)
        image_points = _points(data.get("image_points"), 2, "image_points")
        square_side = data.get("square_side_m")
        object_points = None if square_side not in (None, "", 0) else _points(data.get("object_points"), 3, "object_points")
        pose = estimate_pose(
            camera, image_points, object_points,
            square_side_m=None if square_side in (None, "", 0) else _finite(square_side, "square_side_m", 1e-6),
            object_frame=str(data.get("object_frame", "object")), camera_to_target=profile.camera_to_target,
            max_reprojection_error_px=_finite(data.get("max_reprojection_error_px", 3.0), "max_reprojection_error_px", 0.05, 50.0),
        )
        with self.state_lock:
            self.latest_pose = pose
        return pose.to_dict()

    def calibrate_ground(self, data: dict[str, Any]) -> dict[str, Any]:
        profile = self._profile_for_measurement()
        image_points = _points(data.get("image_points"), 2, "image_points")
        plane_points = _points(data.get("plane_points_m"), 2, "plane_points_m")
        pixel_space = str(data.get("pixel_space", "pixel_raw"))
        if pixel_space == "pixel_raw":
            image_points = profile.camera.undistort_points(image_points)
        elif pixel_space != "pixel_rectified":
            raise ValueError("pixel_space 必须是 pixel_raw 或 pixel_rectified")
        homography = estimate_ground_homography(
            image_points, plane_points, target_frame=profile.target_frame,
            ransac_threshold_m=_finite(data.get("ransac_threshold_m", 0.02), "ransac_threshold_m", 1e-5, 1.0),
        )
        with self.profile_lock:
            profile.ground_homography = homography
            profile.metadata["ground_calibration"] = "point_correspondences"
            path = profile.save(self._profile_path())
        return {"saved": str(path), "profile": self.profile_status()}

    def calibrate_mount(self, data: dict[str, Any]) -> dict[str, Any]:
        profile = self._profile_for_measurement()
        image_points = _points(data.get("image_points"), 2, "image_points")
        if len(image_points) != 4:
            raise ValueError("安装外参标定需要四个板角点")
        width = _finite(data.get("board_width_m"), "board_width_m", 1e-4, 20.0)
        height = _finite(data.get("board_height_m"), "board_height_m", 1e-4, 20.0)
        object_points = np.asarray([[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]], dtype=np.float64)
        pixel_space = str(data.get("pixel_space", "pixel_raw"))
        camera = self._camera_for_space(profile, pixel_space)
        pose = estimate_pose(
            camera, image_points, object_points, object_frame=profile.target_frame,
            max_reprojection_error_px=_finite(data.get("max_reprojection_error_px", 2.0), "max_reprojection_error_px", 0.05, 50.0),
            use_ransac=False,
        )
        if not pose.valid or pose.object_to_camera is None:
            raise ValueError(pose.failure_reason or "安装外参求解失败")
        camera_to_target = pose.object_to_camera.inverse()
        if camera_to_target.translation[2] <= 0:
            raise ValueError("相机位于标定平面下方，请检查四点顺序和场地 +X/+Y 方向")
        homography = ground_homography_from_extrinsics(profile.camera, camera_to_target)
        with self.profile_lock:
            profile.camera_to_target = camera_to_target
            profile.ground_homography = homography
            profile.metadata["mount_calibration"] = {
                "board_width_m": width, "board_height_m": height,
                "reprojection_error_px": pose.reprojection_error_px,
            }
            path = profile.save(self._profile_path())
        with self.state_lock:
            self.latest_pose = pose
        return {"saved": str(path), "pose": pose.to_dict(), "profile": self.profile_status()}

    def _annotate(self, frame: np.ndarray) -> np.ndarray:
        with self.profile_lock:
            profile = self.profile
        with self.state_lock:
            measurement, pose = self.latest_measurement, self.latest_pose
        output = frame
        display_camera = None
        if profile is not None and profile.camera.matches_size(frame):
            if self.settings.undistort_preview:
                output = profile.camera.undistort_frame(frame)
                display_camera = self._camera_for_space(profile, "pixel_rectified")
            else:
                output = frame.copy()
                display_camera = profile.camera
            if self.settings.grid_enabled and profile.camera_to_target is not None:
                output = draw_ground_grid(
                    output, display_camera, profile.camera_to_target,
                    forward_m=self.settings.grid_forward_m, lateral_m=self.settings.grid_lateral_m,
                    step_m=self.settings.grid_step_m,
                )
            if pose is not None and pose.object_to_camera is not None:
                try:
                    rvec, _ = cv2.Rodrigues(pose.object_to_camera.rotation)
                    cv2.drawFrameAxes(
                        output, display_camera.camera_matrix, display_camera.dist_coeffs,
                        rvec, pose.object_to_camera.translation, 0.10, 2,
                    )
                except cv2.error:
                    pass
        else:
            output = frame.copy()
        output = draw_measurement(output, measurement)
        profile_text = "profile=missing" if profile is None else f"profile={profile.profile_id}"
        cv2.putText(output, profile_text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 230, 235), 2, cv2.LINE_AA)
        return output

    def _process_loop(self) -> None:
        last_seen = -1
        while not self.stop_event.is_set():
            packet = wait_for_frame(self.camera_service, last_seen, timeout=0.25)
            frame_freshness = freshness(packet, self.MAX_RESULT_AGE_MS)
            with self.state_lock:
                self.last_source_freshness = frame_freshness
            if packet is None:
                self.stop_event.wait(0.03)
                continue
            if frame_freshness["stale"]:
                with self.state_lock:
                    self.last_error = "视频帧已过期，测量结果已失效"
                self.stop_event.wait(0.03)
                continue
            frame_id, timestamp, frame = packet.frame_id, packet.received_monotonic, packet.image
            if self.last_source_generation != packet.source_generation:
                with self.state_lock:
                    self.latest_measurement = None
                    self.latest_pose = None
                self.last_source_generation = packet.source_generation
                last_seen = -1
            if frame_id == last_seen:
                continue
            if last_seen >= 0 and frame_id > last_seen + 1:
                self.skipped_frames += frame_id - last_seen - 1
            last_seen = frame_id
            now = time.monotonic()
            should_render = now - self._last_preview >= 1.0 / max(self.settings.preview_fps, 1e-3)
            with self.state_lock:
                self.last_input_frame_id = frame_id
                self.last_frame_size = (int(frame.shape[1]), int(frame.shape[0]))
                self.processed_frames += 1
                self.processing_timestamps.append(timestamp)
                self.last_result_capture_monotonic = timestamp
                if len(self.processing_timestamps) > 120:
                    del self.processing_timestamps[:-120]
            if not should_render:
                continue
            try:
                annotated = self._annotate(frame)
                ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, int(self.settings.jpeg_quality)])
                if not ok:
                    raise RuntimeError("JPEG 编码失败")
                error = None
            except Exception as exc:
                encoded, error = None, str(exc)
            with self.state_lock:
                self.last_error = error
                self._last_preview = now
            if encoded is not None:
                with self.frame_condition:
                    self.latest_jpeg = encoded.tobytes()
                    self.output_frame_id += 1
                    self.frame_condition.notify_all()

    def frames(self) -> Iterator[bytes]:
        last_id = -1
        while not self.stop_event.is_set():
            with self.frame_condition:
                self.frame_condition.wait_for(lambda: self.output_frame_id != last_id or self.stop_event.is_set(), timeout=1.0)
                frame_id, jpeg = self.output_frame_id, self.latest_jpeg
            if jpeg is None or frame_id == last_id:
                continue
            last_id = frame_id
            yield b"--frame\r\nContent-Type: image/jpeg\r\n" + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n"

    def birdseye_jpeg(self) -> bytes:
        with self.state_lock:
            measurement = self.latest_measurement
        image = make_birdseye(
            measurement, forward_m=self.settings.grid_forward_m,
            lateral_m=self.settings.grid_lateral_m,
        )
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            raise RuntimeError("鸟瞰图编码失败")
        return encoded.tobytes()

    def _processing_fps(self) -> float:
        with self.state_lock:
            values = list(self.processing_timestamps)
        duration = values[-1] - values[0] if len(values) >= 2 else 0.0
        return (len(values) - 1) / duration if duration > 0 else 0.0

    def status(self) -> dict[str, Any]:
        with self.state_lock:
            result_age_ms = None if self.last_result_capture_monotonic is None else max(
                0.0, (time.monotonic() - self.last_result_capture_monotonic) * 1000.0,
            )
            result_stale = bool(
                result_age_ms is None or result_age_ms > self.MAX_RESULT_AGE_MS
                or self.last_source_generation != self.last_source_freshness.get("source_generation")
            )
            state = {
                "running": self.running,
                "processed_frames": self.processed_frames,
                "skipped_frames": self.skipped_frames,
                "last_input_frame_id": self.last_input_frame_id,
                "frame_size": None if self.last_frame_size is None else list(self.last_frame_size),
                "last_error": self.last_error,
                "measurement": None if self.latest_measurement is None else self.latest_measurement.to_dict(),
                "pose": None if self.latest_pose is None else self.latest_pose.to_dict(),
                "camera_started_by_measurement": self._camera_started_by_measurement,
                "source_freshness": dict(self.last_source_freshness),
                "source_generation": self.last_source_generation,
                "result_age_ms": None if result_age_ms is None else round(result_age_ms, 2),
                "result_stale": result_stale,
            }
        return state | {
            "output_only": True,
            "processing_fps": round(self._processing_fps(), 2),
            "settings": asdict(self.settings),
            "camera": self.camera_service.status(),
            "profile": self.profile_status(),
        }


def create_blueprint(service: WorldMeasurementService) -> Blueprint:
    page = Blueprint(
        "world_measurement", __name__, url_prefix="/world-measurement",
        template_folder="templates", static_folder="static",
    )

    def action(callback: Any, success: int = 200) -> Response:
        try:
            return jsonify(callback()), success
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    page.add_url_rule("/", "index", lambda: render_template("world_measurement/index.html", base_url=page.url_prefix))
    page.add_url_rule("/video_feed", "video_feed", lambda: Response(service.frames(), mimetype="multipart/x-mixed-replace; boundary=frame"))
    page.add_url_rule("/birdseye.jpg", "birdseye", lambda: Response(service.birdseye_jpeg(), mimetype="image/jpeg"))
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule("/api/health", "health", lambda: jsonify({"ok": True, "running": service.running, "output_only": True}))
    page.add_url_rule("/api/start", "start", lambda: action(service.start), methods=["POST"])
    page.add_url_rule("/api/stop", "stop", lambda: action(service.stop), methods=["POST"])
    page.add_url_rule("/api/settings", "settings", lambda: action(lambda: service.update_settings(request.get_json(silent=True) or {})), methods=["POST"])
    page.add_url_rule("/api/profile/reload", "profile_reload", lambda: action(service.reload_profile), methods=["POST"])
    page.add_url_rule("/api/measure", "measure", lambda: action(lambda: service.measure_pixel(request.get_json(silent=True) or {})), methods=["POST"])
    page.add_url_rule("/api/range", "range", lambda: action(lambda: service.estimate_known_size(request.get_json(silent=True) or {})), methods=["POST"])
    page.add_url_rule("/api/pose", "pose", lambda: action(lambda: service.estimate_target_pose(request.get_json(silent=True) or {})), methods=["POST"])
    page.add_url_rule("/api/calibrate/ground", "calibrate_ground", lambda: action(lambda: service.calibrate_ground(request.get_json(silent=True) or {})), methods=["POST"])
    page.add_url_rule("/api/calibrate/mount", "calibrate_mount", lambda: action(lambda: service.calibrate_mount(request.get_json(silent=True) or {})), methods=["POST"])
    return page
