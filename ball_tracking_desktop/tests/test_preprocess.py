from __future__ import annotations

import numpy as np

from ball_tracking_desktop.config import PreprocessConfig
from ball_tracking_desktop.preprocess import ImagePreprocessor


def test_roi_reports_original_offset_and_shape() -> None:
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    result = ImagePreprocessor(PreprocessConfig(
        roi_enabled=True, roi_x=10, roi_y=20, roi_width=40, roi_height=30,
    )).apply(image)
    assert result.offset_xy == (10, 20)
    assert result.frame.shape == (30, 40, 3)


def test_disabled_steps_preserve_image_values() -> None:
    image = np.full((12, 16, 3), 80, dtype=np.uint8)
    result = ImagePreprocessor(PreprocessConfig()).apply(image)
    np.testing.assert_array_equal(result.frame, image)
