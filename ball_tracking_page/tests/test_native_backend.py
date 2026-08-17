from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import ball_tracking_page.core.ncnn_backend as ncnn_backend_module
from ball_tracking_page.core.circle_refine import CircleRefineConfig, refine_circle
from ball_tracking_page.core.circle_refine_native import native_circle_available, refine_circle_native
from ball_tracking_page.core.detector import AdaptiveBallDetector, AdaptiveBallDetectorConfig
from ball_tracking_page.core.models import CircleRefinement
from ball_tracking_page.core.ncnn_backend import CppNcnnBackend, _letterbox

pytestmark = pytest.mark.native


class _FakeBoxes:
    xyxy = np.asarray([[10, 10, 40, 40]], dtype=np.float32)
    conf = np.asarray([0.9], dtype=np.float32)
    cls = np.asarray([0], dtype=np.float32)

    def __len__(self) -> int:
        return 1


class _FakeModel:
    def predict(self, **_: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(boxes=_FakeBoxes())]


def _successful_refiner(_: np.ndarray, box: tuple[float, float, float, float], __: object) -> CircleRefinement:
    return CircleRefinement(True, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), 10, 0.9, 0.1, 20, 30, "ok")


def test_letterbox_returns_model_sized_frame_and_geometry() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, ratio, (pad_x, pad_y) = _letterbox(frame, 512)
    assert padded.shape == (512, 512, 3)
    assert padded.flags.c_contiguous
    assert ratio == 0.4
    assert (pad_x, pad_y) == (0.0, 112.0)


def test_python_model_call_populates_stage_timings() -> None:
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(detection_interval=1), model=_FakeModel(), circle_refiner=_successful_refiner
    )
    result = detector.detect(np.zeros((80, 80, 3), dtype=np.uint8))
    assert result.timings.total_ms >= result.timings.model_call_ms >= result.inference_ms
    assert result.timings.refinement_ms == result.refinement_ms


def test_native_backend_options_are_validated() -> None:
    with pytest.raises(ValueError, match="ncnn_backend"):
        AdaptiveBallDetectorConfig(ncnn_backend="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ncnn_threads"):
        AdaptiveBallDetectorConfig(ncnn_threads=0)
    with pytest.raises(ValueError, match="circle_backend"):
        AdaptiveBallDetectorConfig(circle_backend="invalid")  # type: ignore[arg-type]


@pytest.mark.skipif(not native_circle_available(), reason="native extension is not built")
def test_native_circle_ransac_matches_python_geometry() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.circle(frame, (160, 120), 42, (255, 255, 255), 2, cv2.LINE_AA)
    box = (115.0, 75.0, 205.0, 165.0)
    config = CircleRefineConfig(ransac_iterations=150)

    python_result = refine_circle(frame, box, config)
    native_result = refine_circle_native(frame, box, config)

    assert python_result.success and native_result.success
    assert native_result.candidate_count == python_result.candidate_count
    assert native_result.inlier_count == python_result.inlier_count
    assert native_result.arc_coverage == python_result.arc_coverage
    assert np.allclose(native_result.center_px, python_result.center_px, atol=1e-6)
    assert native_result.radius_px == pytest.approx(python_result.radius_px, abs=1e-6)


def test_cpp_backend_has_safe_missing_extension_error() -> None:
    # Exercise the fallback error even on build hosts with a native module.
    original = ncnn_backend_module._NativeNcnnBackend
    ncnn_backend_module._NativeNcnnBackend = None
    try:
        with pytest.raises(RuntimeError, match="_ncnn_cpp"):
            CppNcnnBackend("models/balls_ncnn_model")
    finally:
        ncnn_backend_module._NativeNcnnBackend = original
