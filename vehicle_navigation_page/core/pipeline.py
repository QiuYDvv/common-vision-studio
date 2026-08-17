"""车辆导航单帧流水线。"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from recognition_core.geometry import CameraCalibration

from .config import NavigationConfig
from .contracts import NavigationResult, TargetEstimate
from .event_detector import RoadEventDetector
from .lane_detector import GuideLineDetector
from .perspective import PerspectiveMapper
from .state_machine import NavigationStateMachine
from .target_detector import VehicleTargetDetector
from .visualization import render_navigation_view


@dataclass(frozen=True, slots=True)
class NavigationPipelineOutput:
    result: NavigationResult
    debug_frame: np.ndarray | None


class VehicleNavigationPipeline:
    def __init__(
        self,
        config: NavigationConfig | None = None,
        *,
        calibration_path: str | Path | None = None,
        require_calibration: bool = True,
        require_metric_perspective: bool = True,
    ) -> None:
        self.config = config or NavigationConfig()
        self.config.validate()
        self.require_calibration = bool(require_calibration)
        self.require_metric_perspective = bool(require_metric_perspective)
        self.mapper = PerspectiveMapper(self.config.perspective, self.config.line)
        self.line_detector = GuideLineDetector(self.config.line, self.config.perspective)
        self.event_detector = RoadEventDetector(self.config.events, self.config.perspective)
        self.state_machine = NavigationStateMachine(self.config.recovery)
        self.target_detector = VehicleTargetDetector(self.config.target, calibration_path)
        self.calibration: CameraCalibration | None = None
        self.calibration_error: str | None = None
        if calibration_path is not None:
            try:
                self.calibration = CameraCalibration.load(calibration_path)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                self.calibration_error = str(exc)
        self._last_target = TargetEstimate()
        self._last_target_frame = -1
        self._last_target_submit_frame = -1
        self._target_thread: threading.Thread | None = None
        self._target_lock = threading.RLock()
        self._target_generation = 0
        self._closed = False

    def reset(self) -> None:
        self.line_detector.reset()
        self.event_detector.reset()
        self.state_machine.reset()
        with self._target_lock:
            self._target_generation += 1
            self._last_target = TargetEstimate()
            self._last_target_frame = -1
            self._last_target_submit_frame = -1

    def set_route(self, values: list[str] | tuple[str, ...]) -> list[str]:
        return self.state_machine.set_route(values)

    def calibration_status(self, frame_shape: tuple[int, int] | None = None) -> dict[str, object]:
        calibration = self.calibration
        matches = False
        if calibration is not None and frame_shape is not None:
            matches = calibration.image_size == (int(frame_shape[1]), int(frame_shape[0]))
        return {
            "available": calibration is not None,
            "image_size": None if calibration is None else list(calibration.image_size),
            "matches_frame": matches,
            "error": self.calibration_error,
        }

    def health(self) -> dict[str, object]:
        return {"target_detector": self.target_detector.health()}

    def _prepare_frame(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.calibration is None or not self.calibration.matches(frame):
            return frame, False
        corrected = cv2.undistort(frame, self.calibration.camera_matrix, self.calibration.dist_coeffs)
        return corrected, self.calibration.control_ready

    def _detect_target_async(self, frame: np.ndarray, frame_id: int, timestamp: float, generation: int) -> None:
        try:
            candidate = self.target_detector.detect(frame, frame_id, timestamp)
        except Exception:
            candidate = TargetEstimate()
        with self._target_lock:
            if self._closed or generation != self._target_generation:
                return
            if candidate.detected or not self._last_target.detected:
                self._last_target = candidate
                self._last_target_frame = frame_id

    def _target(self, frame: np.ndarray, frame_id: int, timestamp: float) -> TargetEstimate:
        with self._target_lock:
            thread_running = bool(self._target_thread and self._target_thread.is_alive())
            due = self._last_target_submit_frame < 0 or frame_id - self._last_target_submit_frame >= self.config.target.detection_interval
            if self.config.target.enabled and not self._closed and not thread_running and due:
                self._last_target_submit_frame = frame_id
                generation = self._target_generation
                self._target_thread = threading.Thread(
                    target=self._detect_target_async,
                    args=(frame.copy(), frame_id, timestamp, generation),
                    name="vehicle-target-detection",
                    daemon=True,
                )
                self._target_thread.start()
            value = self._last_target
            last_frame = self._last_target_frame
        age = 0 if last_frame < 0 else max(0, frame_id - last_frame)
        if age > self.config.target.stale_after_frames:
            with self._target_lock:
                if self._last_target_frame == last_frame:
                    self._last_target = TargetEstimate()
            return TargetEstimate(age_frames=age)
        return TargetEstimate(
            detected=value.detected, target_id=value.target_id, category=value.category,
            confidence=value.confidence, bearing_rad=value.bearing_rad, distance_m=value.distance_m,
            bbox=value.bbox, age_frames=age,
        )

    def close(self) -> None:
        with self._target_lock:
            self._closed = True
            self._target_generation += 1
            thread = self._target_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def process(
        self,
        frame: np.ndarray,
        *,
        frame_id: int,
        timestamp: float,
        render_debug: bool = True,
    ) -> NavigationPipelineOutput:
        if frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError("车辆导航输入必须是非空 BGR uint8 图像")
        started = time.perf_counter()
        prepared, calibration_valid = self._prepare_frame(frame)
        view = self.mapper.apply(prepared)
        line_detection = self.line_detector.detect(view.image)
        events = self.event_detector.detect(line_detection.mask, line_detection.estimate)
        decision, recovery = self.state_machine.update(line_detection.estimate, events, now=timestamp)
        # 标记姿态使用原始图像和原始畸变参数，避免对已去畸变画面重复应用畸变模型。
        target = self._target(frame, frame_id, timestamp)
        calibration_allowed = calibration_valid or not self.require_calibration
        perspective_allowed = view.metric_valid or not self.require_metric_perspective
        control_allowed = bool(
            line_detection.estimate.detected
            and line_detection.estimate.temporally_stable
            and calibration_allowed
            and perspective_allowed
            and decision.command.value not in {"stop", "hold", "search"}
        )
        result = NavigationResult(
            frame_id=frame_id,
            timestamp=timestamp,
            processing_ms=(time.perf_counter() - started) * 1000.0,
            line=line_detection.estimate,
            events=events,
            navigation=decision,
            recovery=recovery,
            target=target,
            calibration_valid=calibration_valid,
            perspective_valid=view.perspective_valid,
            control_allowed=control_allowed,
            debug={
                "view_size": [int(view.image.shape[1]), int(view.image.shape[0])],
                "roi_top": int(view.roi_top),
                "mask_occupancy": round(float(np.count_nonzero(line_detection.mask)) / max(1, line_detection.mask.size), 5),
                "metric_perspective": view.metric_valid,
                "route": self.state_machine.route_status(),
            },
        )
        debug_frame = render_navigation_view(prepared, view, line_detection, result) if render_debug else None
        return NavigationPipelineOutput(result, debug_frame)
