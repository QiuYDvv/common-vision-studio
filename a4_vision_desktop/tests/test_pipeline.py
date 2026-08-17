from __future__ import annotations

import numpy as np

from a4_vision_desktop.config import AppConfig, PreprocessConfig
from a4_vision_desktop.pipeline import A4VisionPipeline


def synthetic_target(width: int = 640, height: int = 480) -> np.ndarray:
    frame = np.full((height, width, 3), 235, dtype=np.uint8)
    frame[70:410, 130:510] = 235
    frame[70:410, 130:145] = 20
    frame[70:410, 495:510] = 20
    frame[70:85, 130:510] = 20
    frame[395:410, 130:510] = 20
    return frame


def test_pipeline_keeps_frame_size_without_calibration() -> None:
    config = AppConfig()
    config.camera.width = 640
    config.camera.height = 480
    config.calibration_path = config.calibration_path.parent / "missing.npz"
    result = A4VisionPipeline(config).process(synthetic_target())

    assert result.overlay_frame.shape == (480, 640, 3)
    assert result.preprocessed_frame.shape == (480, 640, 3)
    assert result.mask is not None
    assert result.calibration_valid is False
    assert result.vision is not None
    assert result.vision.control_allowed is False


def test_roi_preprocessing_preserves_full_image_coordinates() -> None:
    config = AppConfig()
    config.preprocess = PreprocessConfig(roi_enabled=True, roi_x=100, roi_y=50, roi_width=300, roi_height=200)
    frame = synthetic_target()
    output = A4VisionPipeline._preprocess(frame, config.preprocess)

    assert output.shape == frame.shape
    assert np.array_equal(output[:50], frame[:50])
    assert np.array_equal(output[:, :100], frame[:, :100])
