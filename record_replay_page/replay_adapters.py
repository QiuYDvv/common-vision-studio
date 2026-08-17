"""把现有算法核心适配为无硬件输出的同步离线处理器。"""

from __future__ import annotations

import time
from typing import Any

from aiming_target_page.app import AimingSettings, AimingTargetService
from ball_tracking_page.app import BallTrackingService, TrackingSettings
from image_preprocess_page.app import ImagePreprocessService, PreprocessSettings, _to_bgr
from session_core.replay import ReplayFrame
from target_recognition_page.app import RecognitionSettings, TargetRecognitionService
from vehicle_navigation_page.app import VehicleNavigationService, VehicleNavigationSettings


class BallTrackingReplayProcessor:
    def __init__(self, service: BallTrackingService, config: dict[str, Any]) -> None:
        settings = TrackingSettings(**config)
        self.detector = service._new_detector() if settings == service.settings else None
        if self.detector is None:
            from ball_tracking_page.core import AdaptiveBallDetector

            self.detector = AdaptiveBallDetector(service._detector_config(settings))

    def process(self, frame: ReplayFrame) -> dict[str, Any]:
        result = self.detector.detect(
            frame.image,
            timestamp=frame.capture_monotonic_ns / 1_000_000_000.0,
        )
        return BallTrackingService._result_payload(result) or {"count": 0, "balls": []}

    def close(self) -> None:
        self.detector = None  # type: ignore[assignment]


class RecognitionReplayProcessor:
    def __init__(
        self,
        service: TargetRecognitionService,
        config: dict[str, Any],
    ) -> None:
        recognizers = config.get("recognizers", {})
        settings = RecognitionSettings(
            camera_calibration_path=str(config.get("camera_calibration_path", service.settings.camera_calibration_path)),
            jpeg_quality=int(config.get("jpeg_quality", service.settings.jpeg_quality)),
            enabled_recognizers=tuple(name for name, value in recognizers.items() if value.get("enabled")),
            intervals={name: int(value.get("interval", 1)) for name, value in recognizers.items()},
        )
        self.service = TargetRecognitionService(service.camera_service, settings)
        active_model = config.get("active_model")
        if active_model and self.service.yolo_recognizer is not None:
            self.service.yolo_recognizer.activate(str(active_model), warmup_shape=(360, 640))

    def process(self, frame: ReplayFrame) -> dict[str, Any]:
        monotonic = frame.capture_monotonic_ns / 1_000_000_000.0
        context = self.service._context(frame.frame_id, monotonic, frame.image)
        return self.service.engine.process(frame.image, context).to_dict()

    def close(self) -> None:
        # The replay service shares no lifecycle lease with the live page.  Close
        # only the private recognition engine so replay can never stop live video.
        self.service.engine.close()


class VehicleNavigationReplayProcessor:
    def __init__(self, service: VehicleNavigationService, config: dict[str, Any]) -> None:
        settings_values = dict(config)
        route = settings_values.pop("route", [])
        if "source_points_norm" in settings_values:
            settings_values["source_points_norm"] = tuple(
                tuple(float(item) for item in point) for point in settings_values["source_points_norm"]
            )
        self.service = VehicleNavigationService(
            service.camera_service,
            VehicleNavigationSettings(**settings_values),
        )
        if route:
            self.service.pipeline.set_route([str(value) for value in route])

    def process(self, frame: ReplayFrame) -> dict[str, Any]:
        output = self.service.pipeline.process(
            frame.image,
            frame_id=frame.frame_id,
            timestamp=frame.capture_monotonic_ns / 1_000_000_000.0,
            render_debug=False,
        )
        return output.result.to_dict()

    def close(self) -> None:
        # The private pipeline may own a target-recognition worker, but calling
        # VehicleNavigationService.close() would release the live page's lease.
        self.service.pipeline.close()


class AimingReplayProcessor:
    def __init__(self, service: AimingTargetService, config: dict[str, Any]) -> None:
        values = dict(config)
        if "ring_radii_mm" in values:
            values["ring_radii_mm"] = tuple(float(value) for value in values["ring_radii_mm"])
        self.service = AimingTargetService(
            service.camera_service,
            AimingSettings(**values),
            gimbal_service=None,
        )
        self.service._rebuild_pipeline()

    def process(self, frame: ReplayFrame) -> dict[str, Any]:
        process_frame, calibration_valid = self.service._calibrated_frame(frame.image)
        assert self.service.pipeline is not None
        result = self.service.pipeline.process(
            process_frame,
            now=frame.capture_monotonic_ns / 1_000_000_000.0,
            calibration_valid=calibration_valid,
        )
        return AimingTargetService._result_payload(result) or {"detected": False}

    def close(self) -> None:
        if self.service.pipeline is not None:
            self.service.pipeline.reset()


class ImagePreprocessReplayProcessor:
    def __init__(self, service: ImagePreprocessService, config: dict[str, Any]) -> None:
        self.service = ImagePreprocessService(service.camera_service, profile_dir=service.profile_dir)
        self.service.settings = PreprocessSettings(**config)

    def process(self, frame: ReplayFrame) -> dict[str, Any]:
        source = _to_bgr(frame.image)
        roi, roi_info = self.service._crop_roi(source)
        started = time.perf_counter()
        output = self.service._process(roi, stages=False)
        elapsed = (time.perf_counter() - started) * 1000.0
        return {
            "frame_id": frame.frame_id,
            "settings": self.service.settings_dict,
            "stats": self.service._stats(source, roi, output, elapsed, roi_info),
        }

    def close(self) -> None:
        return None


def create_replay_processor(
    module: str,
    services: dict[str, Any],
    snapshot: dict[str, Any],
):
    components = snapshot.get("components", {})
    if module == "ball_tracking":
        return BallTrackingReplayProcessor(services[module], components[module])
    if module == "target_recognition":
        return RecognitionReplayProcessor(services[module], components[module])
    if module == "vehicle_navigation":
        return VehicleNavigationReplayProcessor(services[module], components[module])
    if module == "aiming_target":
        return AimingReplayProcessor(services[module], components[module])
    if module == "image_preprocess":
        return ImagePreprocessReplayProcessor(services[module], components[module])
    raise ValueError(f"不支持离线回放模块：{module}")
