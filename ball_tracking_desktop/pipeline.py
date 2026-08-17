"""Synchronous desktop pipeline: camera, vision, display and safe control."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ball_tracking_page.core import AdaptiveBallDetector, detector_config_for_mode
from ball_tracking_page.core.circle_refine_native import native_circle_available
from ball_tracking_page.core.ncnn_backend import native_ncnn_available
from ball_tracking_page.core.visualization import draw_detections

from .camera import CameraSource
from .config import AppConfig, resolve_path
from .control import ControlBridge, ControlState
from .preprocess import ImagePreprocessor, PreprocessResult


@dataclass(slots=True)
class PipelineTimings:
    capture_wait_ms: float = 0.0
    frame_age_ms: float = 0.0
    capture_fps: float = 0.0
    capture_read_ms: float = 0.0
    capture_dropped: int = 0
    undistort_ms: float = 0.0
    preprocess_ms: float = 0.0
    detection_ms: float = 0.0
    control_ms: float = 0.0
    annotation_ms: float = 0.0
    process_ms: float = 0.0
    display_compose_ms: float = 0.0
    display_wait_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class FrameResult:
    raw: np.ndarray
    corrected: np.ndarray
    preprocessed: PreprocessResult
    annotated: np.ndarray
    detection: Any
    control: ControlState
    processing_ms: float
    fps: float
    timings: PipelineTimings


def _panel(image: np.ndarray, title: str, width: int) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height = max(1, int(round(width * image.shape[0] / max(1, image.shape[1]))))
    output = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(output, (0, 0), (width, 30), (0, 0, 0), -1)
    cv2.putText(output, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def compose_display(result: FrameResult, config: AppConfig) -> np.ndarray:
    panels = [
        _panel(result.raw, "RAW", config.display.panel_width),
        _panel(result.corrected, "UNDISTORT", config.display.panel_width),
        _panel(result.preprocessed.frame, "PREPROCESS", config.display.panel_width),
        _panel(result.annotated, "TRACKING", config.display.panel_width),
    ]
    panel_height = max(panel.shape[0] for panel in panels)
    normalized = [cv2.copyMakeBorder(panel, 0, panel_height - panel.shape[0], 0, 0, cv2.BORDER_CONSTANT)
                  for panel in panels]
    top = cv2.hconcat(normalized[:2])
    bottom = cv2.hconcat(normalized[2:])
    canvas = cv2.vconcat((top, bottom))
    timings = result.timings
    status = (
        f"FPS {result.fps:.1f}  CAP {timings.capture_fps:.1f}  AGE {timings.frame_age_ms:.1f} ms  "
        f"PROC {timings.process_ms:.1f} ms  {result.control.reason}"
    )
    stages = (
        f"WAIT {timings.capture_wait_ms:.1f}  UND {timings.undistort_ms:.1f}  "
        f"PRE {timings.preprocess_ms:.1f}  DET {timings.detection_ms:.1f}  "
        f"CTRL {timings.control_ms:.1f}  UI {timings.display_compose_ms:.1f}/{timings.display_wait_ms:.1f} ms"
    )
    cv2.rectangle(canvas, (0, canvas.shape[0] - 58), (canvas.shape[1], canvas.shape[0]), (0, 0, 0), -1)
    cv2.putText(canvas, status[:180], (10, canvas.shape[0] - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, stages[:180], (10, canvas.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)
    return canvas


class DesktopPipeline:
    _TIMING_NAMES = (
        "capture_wait_ms", "frame_age_ms", "undistort_ms", "preprocess_ms",
        "detection_ms", "control_ms", "annotation_ms", "process_ms",
    )

    def __init__(
        self,
        config: AppConfig,
        *,
        camera: CameraSource | None = None,
        detector: Any | None = None,
        control: ControlBridge | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.camera = camera or CameraSource(config.camera)
        self.preprocessor = ImagePreprocessor(config.preprocess)
        self.detector = detector or self._make_detector()
        self.control = control or ControlBridge(config.control)
        self._times: deque[float] = deque(maxlen=30)
        self._capture_metrics_at = 0.0
        self._capture_fps = 0.0
        self._capture_read_ms = 0.0
        self._capture_dropped = 0
        self._timing_samples: dict[str, deque[float]] = {
            name: deque(maxlen=120) for name in self._TIMING_NAMES
        }
        self._processed_frames = 0

    def _refresh_capture_metrics(self) -> None:
        now = time.monotonic()
        if now - self._capture_metrics_at < 0.5:
            return
        status = self.camera.status()
        self._capture_metrics_at = now
        self._capture_fps = float(status.get("actual_fps") or 0.0)
        self._capture_read_ms = float(status.get("read_latency_ms") or 0.0)
        self._capture_dropped = int(status.get("dropped_frames") or 0)

    def _make_detector(self) -> AdaptiveBallDetector:
        if not native_ncnn_available():
            raise RuntimeError("_ncnn_cpp is unavailable; build ball_tracking_page/cpp on the Raspberry Pi first")
        if not native_circle_available():
            raise RuntimeError("native circle fitter is unavailable; build _ncnn_cpp first")
        model = self.config.model
        return AdaptiveBallDetector(
            detector_config_for_mode(
                model.mode,  # type: ignore[arg-type]
                model_path=resolve_path(model.model_path),
                image_size=model.image_size,
                confidence=model.confidence,
                iou_threshold=model.iou_threshold,
                detection_interval=model.detection_interval,
                track_scale=model.track_scale,
                ncnn_backend="cpp",
                ncnn_threads=model.ncnn_threads,
                circle_backend="cpp",
            )
        )

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        duration = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / duration if duration > 0 else 0.0

    def process(
        self,
        raw: np.ndarray,
        *,
        capture_wait_ms: float = 0.0,
        captured_monotonic: float | None = None,
    ) -> FrameResult:
        started = time.perf_counter()
        timings = PipelineTimings(
            capture_wait_ms=capture_wait_ms,
            frame_age_ms=(
                max(0.0, (time.monotonic() - captured_monotonic) * 1000.0)
                if captured_monotonic is not None else 0.0
            ),
            capture_fps=self._capture_fps,
            capture_read_ms=self._capture_read_ms,
            capture_dropped=self._capture_dropped,
        )
        stage_started = time.perf_counter()
        corrected = self.camera.undistort(raw)
        timings.undistort_ms = (time.perf_counter() - stage_started) * 1000.0
        stage_started = time.perf_counter()
        preprocessed = self.preprocessor.apply(corrected)
        timings.preprocess_ms = (time.perf_counter() - stage_started) * 1000.0
        stage_started = time.perf_counter()
        if captured_monotonic is None:
            detection = self.detector.detect(preprocessed.frame)
        else:
            detection = self.detector.detect(preprocessed.frame, timestamp=captured_monotonic)
        timings.detection_ms = (time.perf_counter() - stage_started) * 1000.0
        stage_started = time.perf_counter()
        control = self.control.update(
            detection,
            (corrected.shape[1], corrected.shape[0]),
            preprocessed.offset_xy,
            result_age_ms=timings.frame_age_ms + timings.detection_ms,
        )
        timings.control_ms = (time.perf_counter() - stage_started) * 1000.0
        self._times.append(time.monotonic())
        stage_started = time.perf_counter()
        annotated = draw_detections(preprocessed.frame, detection, fps=self.fps)
        cv2.putText(annotated, self.control.status_text(), (10, min(58, annotated.shape[0] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)
        timings.annotation_ms = (time.perf_counter() - stage_started) * 1000.0
        timings.process_ms = (time.perf_counter() - started) * 1000.0
        for name in self._TIMING_NAMES:
            self._timing_samples[name].append(float(getattr(timings, name)))
        return FrameResult(
            raw=raw,
            corrected=corrected,
            preprocessed=preprocessed,
            annotated=annotated,
            detection=detection,
            control=control,
            processing_ms=timings.process_ms,
            fps=self.fps,
            timings=timings,
        )

    def reset(self) -> None:
        self.detector = self._make_detector()
        self._times.clear()
        for values in self._timing_samples.values():
            values.clear()

    def summary(self) -> dict[str, object]:
        means = {
            name: round(sum(values) / len(values), 3) if values else 0.0
            for name, values in self._timing_samples.items()
        }
        return {
            "processed_frames": self._processed_frames,
            "processing_fps": round(self.fps, 2),
            "capture_fps": round(self._capture_fps, 2),
            "capture_read_ms": round(self._capture_read_ms, 3),
            "capture_dropped": self._capture_dropped,
            "mean_ms": means,
        }

    def run(self, *, display: bool = True, max_frames: int | None = None) -> int:
        self.camera.open()
        self.control.start()
        paused = False
        processed = 0
        last_result: FrameResult | None = None
        try:
            while True:
                if not paused:
                    wait_started = time.perf_counter()
                    frame = self.camera.wait_for_frame(timeout=0.25)
                    capture_wait_ms = (time.perf_counter() - wait_started) * 1000.0
                    if frame is None:
                        if display:
                            blank = np.zeros((360, 640, 3), dtype=np.uint8)
                            cv2.putText(blank, self.camera.last_error or "camera unavailable", (20, 180),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 180, 255), 2, cv2.LINE_AA)
                            cv2.imshow(self.config.display.window_name, blank)
                            key = cv2.waitKey(50) & 0xFF
                            if key in (27, ord("q")):
                                break
                        continue
                    self._refresh_capture_metrics()
                    last_result = self.process(
                        frame.image,
                        capture_wait_ms=capture_wait_ms,
                        captured_monotonic=frame.captured_monotonic,
                    )
                    processed += 1
                    self._processed_frames = processed
                if display and last_result is not None:
                    compose_started = time.perf_counter()
                    canvas = compose_display(last_result, self.config)
                    last_result.timings.display_compose_ms = (time.perf_counter() - compose_started) * 1000.0
                    wait_started = time.perf_counter()
                    cv2.imshow(self.config.display.window_name, canvas)
                    key = cv2.waitKey(30 if paused else self.config.display.wait_ms) & 0xFF
                    last_result.timings.display_wait_ms = (time.perf_counter() - wait_started) * 1000.0
                    if key in (27, ord("q")):
                        break
                    if key == ord(" "):
                        paused = not paused
                    elif key == ord("r"):
                        self.reset()
                    elif key == ord("e"):
                        self.control.emergency_stop()
                elif max_frames is not None and processed >= max_frames:
                    break
                if max_frames is not None and processed >= max_frames:
                    break
        finally:
            self.control.stop()
            self.camera.close()
            if display:
                cv2.destroyAllWindows()
        return processed


__all__ = ["DesktopPipeline", "FrameResult", "PipelineTimings", "compose_display"]
