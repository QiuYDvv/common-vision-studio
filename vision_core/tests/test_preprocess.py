from __future__ import annotations

import numpy as np
import pytest

from vision_core.preprocess import apply_gamma, preprocess_image, resolve_roi


def test_gamma_semantics_are_consistent() -> None:
    image = np.full((8, 9, 3), 96, np.uint8)
    assert float(apply_gamma(image, 0.6).mean()) > float(image.mean())
    assert float(apply_gamma(image, 1.6).mean()) < float(image.mean())


def test_roi_can_crop_or_preserve_raw_coordinates() -> None:
    image = np.zeros((60, 80, 3), np.uint8)
    image[20:40, 10:30] = 120
    cropped = preprocess_image(
        image,
        roi_enabled=True,
        roi_x=10,
        roi_y=20,
        roi_width=20,
        roi_height=20,
    )
    preserved = preprocess_image(
        image,
        roi_enabled=True,
        roi_x=10,
        roi_y=20,
        roi_width=20,
        roi_height=20,
        gamma=0.8,
        preserve_canvas=True,
    )
    assert cropped.frame.shape == (20, 20, 3)
    assert cropped.offset_xy == (10, 20)
    assert preserved.frame.shape == image.shape
    np.testing.assert_array_equal(preserved.frame[:20], image[:20])


def test_invalid_roi_is_rejected_once_for_all_consumers() -> None:
    image = np.zeros((20, 30, 3), np.uint8)
    with pytest.raises(ValueError, match="超出图像范围"):
        resolve_roi(image, enabled=True, x=25, y=0, width=10, height=10)
