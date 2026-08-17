from __future__ import annotations

import numpy as np

from ball_tracking_desktop.config import AppConfig, CameraConfig
from ball_tracking_desktop.pipeline import DesktopPipeline


class FakeCamera:
    calibration_loaded = False

    def undistort(self, image):
        return image.copy()


class FakeDetector:
    def detect(self, frame):
        return type("Detection", (), {
            "balls": (), "count": 0, "inference_ms": 0.0, "refinement_ms": 0.0,
            "refined_count": 0, "reused_count": 0,
        })()


def test_pipeline_processes_a_frame_without_hardware() -> None:
    config = AppConfig(camera=CameraConfig(require_calibration=False))
    pipeline = DesktopPipeline(config, camera=FakeCamera(), detector=FakeDetector())
    result = pipeline.process(np.zeros((80, 100, 3), dtype=np.uint8))
    assert result.corrected.shape == (80, 100, 3)
    assert result.annotated.shape == (80, 100, 3)
    assert result.control.reason == "no_target"
    assert result.timings.process_ms >= 0
    assert result.timings.detection_ms >= 0
