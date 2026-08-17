"""录制回放页面的服务编排、配置适配和后台离线任务。"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2

from aiming_target_page.app import AimingSettings, AimingTargetService
from ball_tracking_page.app import BallTrackingService, TrackingSettings
from camera_calibration_page.app import CalibrationSettings, CameraCalibrationService
from camera_capture_page.app import CaptureSettings
from gimbal_comm.config import GimbalCommConfig
from gimbal_control_page.app import GimbalControlService, GimbalControlSettings
from image_preprocess_page.app import ImagePreprocessService, PreprocessSettings
from session_core.config import ConfigComponent, ConfigRegistry, PresetStore
from session_core.recorder import RecordOptions, SessionRecorder, SessionStore
from session_core.replay import ReplayRunner, SessionReader
from target_recognition_page.app import TargetRecognitionService
from vehicle_navigation_page.app import VehicleNavigationService, VehicleNavigationSettings
from video_source_page.core import VideoSourceManager, VideoSourceSettings
from world_measurement_page.app import WorldMeasurementService, WorldMeasurementSettings

from .replay_adapters import create_replay_processor

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA_ROOT = ROOT / "data"
REPLAY_MODULES = (
    "image_preprocess",
    "target_recognition",
    "ball_tracking",
    "aiming_target",
    "vehicle_navigation",
)


def _require_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须是对象")
    return value


class RecordReplayService:
    def __init__(
        self,
        *,
        calibration_service: CameraCalibrationService,
        capture_service: Any,
        preprocess_service: ImagePreprocessService,
        recognition_service: TargetRecognitionService,
        tracking_service: BallTrackingService,
        aiming_service: AimingTargetService,
        gimbal_service: GimbalControlService,
        navigation_service: VehicleNavigationService,
        world_measurement_service: WorldMeasurementService | None = None,
        data_root: str | Path = DATA_ROOT,
        asset_root: str | Path = PROJECT_ROOT,
    ) -> None:
        self.calibration_service = calibration_service
        self.capture_service = capture_service
        self.local_capture_service = (
            capture_service.local_service
            if isinstance(capture_service, VideoSourceManager)
            else capture_service
        )
        self.preprocess_service = preprocess_service
        self.recognition_service = recognition_service
        self.tracking_service = tracking_service
        self.aiming_service = aiming_service
        self.gimbal_service = gimbal_service
        self.navigation_service = navigation_service
        self.world_measurement_service = world_measurement_service
        self.asset_root = Path(asset_root).resolve()
        self.services = {
            "image_preprocess": preprocess_service,
            "target_recognition": recognition_service,
            "ball_tracking": tracking_service,
            "aiming_target": aiming_service,
            "vehicle_navigation": navigation_service,
        }

        self.data_root = Path(data_root).resolve()
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.registry = ConfigRegistry()
        self._register_components()
        self._register_assets()
        self.session_store = SessionStore(self.data_root / "sessions")
        self.preset_store = PresetStore(self.data_root / "presets", self.registry)
        self.recorder = SessionRecorder(
            self.session_store,
            snapshot_provider=self.registry.snapshot,
        )
        self.replay_runner = ReplayRunner(self.session_store)
        self._job_lock = threading.RLock()
        self._replay_job: dict[str, Any] = {"state": "idle"}
        self._replay_thread: threading.Thread | None = None
        self._last_auto_snapshot_session: str | None = None

    def _register_components(self) -> None:
        self.registry.register(ConfigComponent(
            "camera_capture",
            lambda: asdict(self.local_capture_service.settings),
            self._validate_capture,
            self.local_capture_service.update_settings,
        ))
        if isinstance(self.capture_service, VideoSourceManager):
            self.registry.register(ConfigComponent(
                "video_source",
                lambda: self.capture_service.settings.to_dict(redact=True),
                self._validate_video_source,
                self._apply_video_source,
            ))
        self.registry.register(ConfigComponent(
            "camera_calibration",
            lambda: asdict(self.calibration_service.settings),
            self._validate_calibration,
            self._apply_calibration,
        ))
        self.registry.register(ConfigComponent(
            "image_preprocess",
            lambda: self.preprocess_service.settings_dict,
            self._validate_preprocess,
            self.preprocess_service.update_settings,
        ))
        self.registry.register(ConfigComponent(
            "target_recognition",
            self._export_recognition,
            self._validate_recognition,
            self._apply_recognition,
        ))
        self.registry.register(ConfigComponent(
            "ball_tracking",
            lambda: asdict(self.tracking_service.settings),
            self._validate_tracking,
            self.tracking_service.update_settings,
        ))
        self.registry.register(ConfigComponent(
            "aiming_target",
            lambda: asdict(self.aiming_service.settings),
            self._validate_aiming,
            self.aiming_service.update_settings,
        ))
        self.registry.register(ConfigComponent(
            "vehicle_navigation",
            self._export_navigation,
            self._validate_navigation,
            self._apply_navigation,
        ))
        self.registry.register(ConfigComponent(
            "gimbal",
            self._export_gimbal,
            self._validate_gimbal,
            self._apply_gimbal,
        ))
        if self.world_measurement_service is not None:
            self.registry.register(ConfigComponent(
                "world_measurement",
                lambda: asdict(self.world_measurement_service.settings),
                self._validate_world_measurement,
                self.world_measurement_service.update_settings,
            ))

    def _register_assets(self) -> None:
        self.registry.register_asset(
            "camera_calibration",
            self.calibration_service.result_path,
            optional=True,
        )
        self.registry.register_asset(
            "laser_reference",
            self.aiming_service._resolve_path(self.aiming_service.settings.laser_reference_path),
            optional=True,
        )
        self.registry.register_asset(
            "preprocess_profiles",
            self.preprocess_service.profile_dir,
            optional=True,
        )
        self.registry.register_asset(
            "recognition_templates",
            self.asset_root / "target_recognition_page" / "reference_templates",
            optional=True,
        )
        self.registry.register_asset(
            "recognition_models",
            self.asset_root / "target_recognition_page" / "models",
            include_in_light=False,
            optional=True,
        )
        self.registry.register_asset(
            "tracking_models",
            self.asset_root / "ball_tracking_page" / "models",
            include_in_light=False,
            optional=True,
        )
        if self.world_measurement_service is not None:
            self.registry.register_asset(
                "world_measurement_profile",
                self.world_measurement_service._profile_path(),
                optional=True,
            )

    @staticmethod
    def _validate_capture(value: dict[str, Any]) -> None:
        settings = CaptureSettings(**_require_object(value, "相机配置"))
        if settings.camera_backend not in {"opencv", "picamera2"}:
            raise ValueError("camera_backend 必须是 opencv 或 picamera2")
        if settings.camera_index < 0 or settings.width < 160 or settings.height < 120 or settings.fps <= 0:
            raise ValueError("相机配置范围无效")

    @staticmethod
    def _validate_calibration(value: dict[str, Any]) -> None:
        settings = CalibrationSettings(**_require_object(value, "标定配置"))
        if settings.pattern_cols < 2 or settings.pattern_rows < 2 or settings.square_size <= 0:
            raise ValueError("棋盘格配置无效")
        if settings.min_images < 3 or settings.width < 160 or settings.height < 120:
            raise ValueError("标定采集配置无效")

    def _validate_video_source(self, value: dict[str, Any]) -> None:
        current = self.capture_service.settings if isinstance(self.capture_service, VideoSourceManager) else None
        VideoSourceSettings.from_mapping(_require_object(value, "视频源配置"), current)

    def _apply_video_source(self, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(self.capture_service, VideoSourceManager):
            raise RuntimeError("当前入口不支持统一视频源")
        values = dict(value)
        uri = str(values.get("uri", ""))
        if "***@" in uri:
            current = self.capture_service.settings
            if values.get("source_id") != current.source_id:
                raise ValueError("配置包中的视频源凭据已脱敏，请先重新填写 URI")
            values["uri"] = current.uri
        values.pop("source_id", None)
        return self.capture_service.configure(values)

    def _apply_calibration(self, value: dict[str, Any]) -> dict[str, Any]:
        was_running = self.calibration_service.running
        if was_running:
            self.calibration_service.stop()
        result = self.calibration_service.update_settings(value)
        if was_running:
            self.calibration_service.start()
        return result

    @staticmethod
    def _validate_preprocess(value: dict[str, Any]) -> None:
        settings = PreprocessSettings(**_require_object(value, "预处理配置"))
        if settings.gamma <= 0 or settings.clahe_grid_size < 2 or settings.roi_x < 0 or settings.roi_y < 0:
            raise ValueError("预处理配置无效")

    def _export_recognition(self) -> dict[str, Any]:
        states = self.recognition_service.engine.status()
        model = self.recognition_service.model_status().get("yolo", {})
        return {
            "camera_calibration_path": self.recognition_service.settings.camera_calibration_path,
            "jpeg_quality": int(self.recognition_service.settings.jpeg_quality),
            "recognizers": {
                name: {
                    "enabled": bool(state.get("enabled")),
                    "interval": int(state.get("interval", 1)),
                }
                for name, state in states.items()
            },
            "active_model": model.get("active_model"),
        }

    def _validate_recognition(self, value: dict[str, Any]) -> None:
        value = _require_object(value, "识别配置")
        jpeg_quality = int(value.get("jpeg_quality", 82))
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("识别 JPEG 质量无效")
        recognizers = _require_object(value.get("recognizers", {}), "recognizers")
        known = set(self.recognition_service.engine.status())
        unknown = set(recognizers) - known
        if unknown:
            raise ValueError(f"未知识别器：{sorted(unknown)}")
        for name, config in recognizers.items():
            if not isinstance(config, dict) or int(config.get("interval", 1)) < 1:
                raise ValueError(f"识别器 {name} 配置无效")

    def _apply_recognition(self, value: dict[str, Any]) -> dict[str, Any]:
        self.recognition_service.settings.camera_calibration_path = str(value.get(
            "camera_calibration_path", self.recognition_service.settings.camera_calibration_path
        ))
        self.recognition_service.settings.jpeg_quality = int(value.get("jpeg_quality", 82))
        result = self.recognition_service.configure({"recognizers": value.get("recognizers", {})})
        self.recognition_service.reload_resources()
        active_model = value.get("active_model")
        if active_model and self.recognition_service.yolo_recognizer is not None:
            current = self.recognition_service.yolo_recognizer.health().get("active_model")
            if current != active_model:
                self.recognition_service.yolo_recognizer.activate(str(active_model), warmup_shape=(360, 640))
        return result

    def _validate_tracking(self, value: dict[str, Any]) -> None:
        settings = TrackingSettings(**_require_object(value, "追踪配置"))
        self.tracking_service._detector_config(settings)

    def _validate_aiming(self, value: dict[str, Any]) -> None:
        values = _require_object(value, "瞄准配置").copy()
        if "ring_radii_mm" in values:
            values["ring_radii_mm"] = tuple(values["ring_radii_mm"])
        settings = AimingSettings(**values)
        if settings.board_width_mm <= 0 or settings.board_height_mm <= 0 or settings.seconds_per_ring <= 0:
            raise ValueError("瞄准配置无效")

    def _export_navigation(self) -> dict[str, Any]:
        value = asdict(self.navigation_service.settings)
        value["route"] = self.navigation_service.pipeline.state_machine.route_status().get("pending", [])
        return value

    def _validate_navigation(self, value: dict[str, Any]) -> None:
        values = _require_object(value, "导航配置").copy()
        route = values.pop("route", [])
        if "source_points_norm" in values:
            values["source_points_norm"] = tuple(tuple(point) for point in values["source_points_norm"])
        settings = VehicleNavigationSettings(**values)
        self.navigation_service._validate_settings(settings)
        self.navigation_service._config_from_settings(settings)
        if not isinstance(route, (list, tuple)) or any(item not in {"left", "right", "straight"} for item in route):
            raise ValueError("导航路线无效")

    def _apply_navigation(self, value: dict[str, Any]) -> dict[str, Any]:
        values = dict(value)
        route = values.pop("route", [])
        result = self.navigation_service.update_settings(values)
        self.navigation_service.set_route({"commands": route})
        return result

    def _export_gimbal(self) -> dict[str, Any]:
        control = asdict(self.gimbal_service.settings)
        control["laser_authorized"] = False
        return {
            "communication": asdict(self.gimbal_service.client.config),
            "control": control,
        }

    @staticmethod
    def _validate_gimbal(value: dict[str, Any]) -> None:
        value = _require_object(value, "云台配置")
        communication = GimbalCommConfig(**_require_object(value.get("communication"), "communication"))
        communication.validate()
        control_values = _require_object(value.get("control"), "control").copy()
        control_values["laser_authorized"] = False
        GimbalControlSettings(**control_values).validate()

    def _apply_gimbal(self, value: dict[str, Any]) -> dict[str, Any]:
        was_running = self.gimbal_service.running
        if was_running:
            self.gimbal_service.stop()
        communication = GimbalCommConfig(**value["communication"])
        communication.validate()
        for name, item in asdict(communication).items():
            setattr(self.gimbal_service.client.config, name, item)
        control_values = dict(value["control"])
        control_values["laser_authorized"] = False
        settings = GimbalControlSettings(**control_values)
        settings.validate()
        self.gimbal_service.settings = settings
        if was_running:
            self.gimbal_service.start()
        return self._export_gimbal()

    @staticmethod
    def _validate_world_measurement(value: dict[str, Any]) -> None:
        settings = WorldMeasurementSettings(**_require_object(value, "世界坐标配置"))
        if not settings.camera_calibration_path or not settings.profile_path or not settings.target_frame:
            raise ValueError("世界坐标配置路径和坐标系不能为空")
        if not 0.2 <= settings.grid_forward_m <= 20.0:
            raise ValueError("grid_forward_m 必须位于 [0.2, 20.0]")
        if not 0.1 <= settings.grid_lateral_m <= 10.0:
            raise ValueError("grid_lateral_m 必须位于 [0.1, 10.0]")
        if not 0.02 <= settings.grid_step_m <= 5.0:
            raise ValueError("grid_step_m 必须位于 [0.02, 5.0]")
        if not 1.0 <= settings.preview_fps <= 30.0 or not 1 <= settings.jpeg_quality <= 100:
            raise ValueError("世界坐标预览参数无效")

    def status(self) -> dict[str, Any]:
        with self._job_lock:
            replay = dict(self._replay_job)
        return {
            "recorder": self.recorder.status(),
            "replay": replay,
            "pointers": self.preset_store.pointers(),
            "components": self.registry.component_names(),
            "replay_modules": list(REPLAY_MODULES),
        }

    def start_recording(self, payload: dict[str, Any]) -> dict[str, Any]:
        modules = payload.get("modules", [])
        if not isinstance(modules, (list, tuple)):
            raise ValueError("modules 必须是数组")
        unknown = set(modules) - set(REPLAY_MODULES)
        if unknown:
            raise ValueError(f"未知录制模块：{sorted(unknown)}")
        options = RecordOptions(
            name=str(payload.get("name", "现场会话")),
            modules=tuple(str(value) for value in modules),
            record_source=bool(payload.get("record_source", True)),
            record_processed=bool(payload.get("record_processed", True)),
            record_serial=bool(payload.get("record_serial", True)),
            video_codec=str(payload.get("video_codec", "MJPG")),
            source_fps=float(payload.get(
                "source_fps",
                getattr(self.local_capture_service.settings, "fps", 60.0),
            )),
            processed_fps=float(payload.get("processed_fps", 12.0)),
            jpeg_quality=int(payload.get("jpeg_quality", 90)),
            notes=str(payload.get("notes", "")),
        )
        return self.recorder.start(options)

    def stop_recording(self) -> dict[str, Any]:
        result = self.recorder.stop()
        session_id = result.get("session_id")
        if session_id and session_id != self._last_auto_snapshot_session and not result.get("last_error") and (
            int(result.get("frames_written", 0)) > 0 or int(result.get("results_written", 0)) > 0
        ):
            config_dir = self.session_store.session_path(session_id) / "config"
            snapshot_path = config_dir / "snapshot_end.json"
            if not snapshot_path.is_file():
                snapshot_path = config_dir / "snapshot.json"
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            preset = self.preset_store.save(
                "auto-last-successful",
                notes=f"会话 {session_id} 自动记录的最近成功参数",
                snapshot=snapshot,
            )
            self.preset_store.mark(preset["preset_id"], "last_valid")
            result["last_valid_preset"] = preset
            self._last_auto_snapshot_session = session_id
        return result

    def session_detail(self, session_id: str) -> dict[str, Any]:
        reader = SessionReader(self.session_store, session_id)
        connection = sqlite3.connect(reader.database_path)
        try:
            result_modules = {
                row[0]: row[1]
                for row in connection.execute("SELECT module, COUNT(*) FROM results GROUP BY module")
            }
            serial_count = connection.execute("SELECT COUNT(*) FROM serial_events").fetchone()[0]
            system_count = connection.execute("SELECT COUNT(*) FROM system_events").fetchone()[0]
        finally:
            connection.close()
        return {
            "manifest": reader.manifest,
            "result_modules": result_modules,
            "serial_event_count": serial_count,
            "system_event_count": system_count,
            "runs": self.replay_runner.list_runs(session_id),
        }

    def delete_session(self, session_id: str) -> dict[str, str]:
        session_id = str(session_id)
        if self.recorder.running and self.recorder.session_id == session_id:
            raise RuntimeError("当前会话正在录制，请先停止并保存")
        with self._job_lock:
            if self._replay_thread is not None and self._replay_thread.is_alive():
                if self._replay_job.get("session_id") == session_id:
                    raise RuntimeError("当前会话正在离线重跑，请等待任务结束")
        return self.session_store.delete(session_id)

    def timeline(self, session_id: str, *, limit: int = 500) -> dict[str, Any]:
        if not 1 <= limit <= 5000:
            raise ValueError("limit 必须位于 [1, 5000]")
        reader = SessionReader(self.session_store, session_id)
        connection = sqlite3.connect(reader.database_path)
        connection.row_factory = sqlite3.Row
        try:
            results = [
                {
                    "type": "result",
                    "module": row["module"],
                    "frame_id": row["input_frame_id"],
                    "monotonic_ns": row["capture_monotonic_ns"],
                    "media_track": row["media_track"],
                    "media_segment": row["media_segment"],
                    "media_frame_index": row["media_frame_index"],
                    "processing_ms": row["processing_ms"],
                    "payload": json.loads(row["payload_json"]),
                }
                for row in connection.execute(
                    "SELECT * FROM results ORDER BY id DESC LIMIT ?", (limit,)
                )
            ]
            serial = [
                {
                    "type": "serial",
                    "direction": row["direction"],
                    "monotonic_ns": row["monotonic_ns"],
                    "port": row["port"],
                    "data_hex": bytes(row["data"]).hex(),
                    "decoded": None if row["decoded_json"] is None else json.loads(row["decoded_json"]),
                }
                for row in connection.execute(
                    "SELECT * FROM serial_events ORDER BY id DESC LIMIT ?", (limit,)
                )
            ]
            system = [
                {
                    "type": "system",
                    "category": row["category"],
                    "message": row["message"],
                    "monotonic_ns": row["monotonic_ns"],
                    "details": json.loads(row["details_json"]),
                }
                for row in connection.execute(
                    "SELECT * FROM system_events ORDER BY id DESC LIMIT ?", (limit,)
                )
            ]
        finally:
            connection.close()
        events = sorted(results + serial + system, key=lambda row: row["monotonic_ns"])
        return {"events": events[-limit:]}

    def playback_info(self, session_id: str) -> dict[str, Any]:
        return SessionReader(self.session_store, session_id).playback_info()

    def playback_frame(
        self,
        session_id: str,
        track: str = "source",
        *,
        index: int | None = None,
        frame_id: int | None = None,
        at_ns: int | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        return SessionReader(self.session_store, session_id).read_track_frame(
            track, index=index, frame_id=frame_id, at_ns=at_ns,
        )

    def playback_frames(self, session_id: str, *, fps: float = 12.0) -> Iterator[bytes]:
        if not 0 < fps <= 60:
            raise ValueError("回放 FPS 必须位于 (0, 60]")
        reader = SessionReader(self.session_store, session_id)
        period = 1.0 / fps
        next_frame = time.perf_counter()
        for frame in reader.frames():
            ok, encoded = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                continue
            data = encoded.tobytes()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n" + f"Content-Length: {len(data)}\r\n\r\n".encode() + data + b"\r\n"
            next_frame += period
            delay = next_frame - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

    def start_replay(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = str(payload.get("session_id", ""))
        module = str(payload.get("module", ""))
        if module not in REPLAY_MODULES:
            raise ValueError("不支持的离线回放模块")
        SessionReader(self.session_store, session_id)
        preset_id = payload.get("preset_id")
        if preset_id:
            snapshot = self.preset_store.load(str(preset_id))["snapshot"]
        else:
            snapshot = self.registry.snapshot()
        if module not in snapshot.get("components", {}):
            raise ValueError(f"快照缺少模块配置：{module}")
        max_frames = payload.get("max_frames")
        max_frames = None if max_frames in (None, "") else int(max_frames)
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames 必须大于 0")
        with self._job_lock:
            if self._replay_thread is not None and self._replay_thread.is_alive():
                raise RuntimeError("已有离线回放任务正在运行")
            self._replay_job = {
                "state": "queued",
                "session_id": session_id,
                "module": module,
                "preset_id": preset_id,
                "processed_frames": 0,
                "result": None,
                "error": None,
            }

            def worker() -> None:
                with self._job_lock:
                    self._replay_job["state"] = "running"
                try:
                    processor = create_replay_processor(module, self.services, snapshot)

                    def progress(count: int) -> None:
                        with self._job_lock:
                            self._replay_job["processed_frames"] = count

                    result = self.replay_runner.run(
                        session_id,
                        module,
                        processor,
                        config_snapshot=snapshot,
                        max_frames=max_frames,
                        progress=progress,
                    )
                    with self._job_lock:
                        self._replay_job.update({"state": "complete", "result": result})
                except Exception as exc:
                    with self._job_lock:
                        self._replay_job.update({"state": "failed", "error": str(exc)})

            self._replay_thread = threading.Thread(target=worker, name="offline-replay", daemon=True)
            self._replay_thread.start()
            return dict(self._replay_job)

    def compare_runs(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.replay_runner.compare(
            str(payload.get("session_id", "")),
            str(payload.get("run_a", "")),
            str(payload.get("run_b", "")),
        )

    def close(self) -> None:
        self.recorder.stop()
