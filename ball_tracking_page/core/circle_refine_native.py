"""Python/OpenCV candidate extraction with a native C++ circle RANSAC core."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from .circle_refine import (
    CircleRefineConfig,
    _cached_ransac_triplets,
    _canny_thresholds,
    refine_circle,
)
from .models import CircleRefinement
from .ncnn_backend import _NativeNcnnBackend

_native_fitter: Any | None = None


def native_circle_available() -> bool:
    """Return whether the optional C++ extension can run circle fitting."""

    return _NativeNcnnBackend is not None


def _get_native_fitter() -> Any | None:
    global _native_fitter
    if _NativeNcnnBackend is None:
        return None
    if _native_fitter is None:
        # Empty model path creates a fit-only instance and avoids loading NCNN
        # detector weights a second time.
        _native_fitter = _NativeNcnnBackend("", 1)
    return _native_fitter


def _fallback(
    center: tuple[float, float],
    radius: float,
    candidate_count: int,
    reason: str,
    *,
    arc_coverage: float = 0.0,
    mean_residual_px: float | None = None,
    inlier_count: int = 0,
) -> CircleRefinement:
    return CircleRefinement(
        success=False,
        center_px=center,
        radius_px=radius,
        arc_coverage=arc_coverage,
        mean_residual_px=mean_residual_px,
        inlier_count=inlier_count,
        candidate_count=candidate_count,
        reason=reason,
    )


def refine_circle_native(
    frame: np.ndarray,
    box_xyxy: Sequence[float],
    config: CircleRefineConfig | None = None,
    *,
    rng: np.random.Generator | None = None,
) -> CircleRefinement:
    """Refine one detection using Python edge extraction and C++ RANSAC.

    A caller-provided RNG requests the legacy Python implementation because
    the native path intentionally uses the cached deterministic triplets.
    """

    if rng is not None or not native_circle_available():
        return refine_circle(frame, box_xyxy, config, rng=rng)

    config = config or CircleRefineConfig()
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("frame must be a non-empty numpy.ndarray")
    if frame.ndim not in (2, 3):
        raise ValueError("frame must be grayscale or color image")
    if len(box_xyxy) != 4:
        raise ValueError("box_xyxy must contain four coordinates")

    x1, y1, x2, y2 = (float(value) for value in box_xyxy)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("box coordinates must be finite")
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        raise ValueError("box width and height must be positive")

    box_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    expected_radius = (width + height) / 4.0
    max_box_side = max(width, height)
    padding_x = width * config.roi_expand_ratio
    padding_y = height * config.roi_expand_ratio
    frame_height, frame_width = frame.shape[:2]
    left = max(0, int(math.floor(x1 - padding_x)))
    top = max(0, int(math.floor(y1 - padding_y)))
    right = min(frame_width, int(math.ceil(x2 + padding_x)) + 1)
    bottom = min(frame_height, int(math.ceil(y2 + padding_y)) + 1)
    if left >= right or top >= bottom:
        return _fallback(box_center, expected_radius, 0, "ROI outside image")

    roi = frame[top:bottom, left:right]
    if roi.ndim == 3:
        if roi.shape[2] == 4:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGRA2GRAY)
        elif roi.shape[2] == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("color frame must have 3 or 4 channels")
    else:
        gray = roi
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    blurred = cv2.GaussianBlur(gray, (config.blur_kernel_size, config.blur_kernel_size), 0)
    canny_thresholds = _canny_thresholds(blurred, config)
    edges = cv2.Canny(blurred, canny_thresholds[0], canny_thresholds[1])
    gradient_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    local_y, local_x = np.nonzero(edges)
    if local_x.size == 0:
        return _fallback(box_center, expected_radius, 0, "no edges in ROI")

    global_x = local_x.astype(np.float64) + left
    global_y = local_y.astype(np.float64) + top
    radial_x = global_x - box_center[0]
    radial_y = global_y - box_center[1]
    radial_distance = np.hypot(radial_x, radial_y)
    sampled_gradient_x = gradient_x[local_y, local_x].astype(np.float64)
    sampled_gradient_y = gradient_y[local_y, local_x].astype(np.float64)
    gradient_norm = np.hypot(sampled_gradient_x, sampled_gradient_y)
    denominator = gradient_norm * np.maximum(radial_distance, 1e-8)
    alignment = np.zeros_like(denominator)
    valid_denominator = denominator > 1e-8
    alignment[valid_denominator] = np.abs(
        sampled_gradient_x[valid_denominator] * radial_x[valid_denominator]
        + sampled_gradient_y[valid_denominator] * radial_y[valid_denominator]
    ) / denominator[valid_denominator]
    candidate_mask = (
        (radial_distance >= config.annulus_inner_ratio * expected_radius)
        & (radial_distance <= config.annulus_outer_ratio * expected_radius)
        & (alignment >= config.min_gradient_alignment)
    )
    points = np.ascontiguousarray(
        np.column_stack((global_x[candidate_mask], global_y[candidate_mask])), dtype=np.float64
    )
    candidate_count = len(points)
    if candidate_count < config.min_candidate_points:
        return _fallback(box_center, expected_radius, candidate_count, "too few candidate edge points")

    samples = np.ascontiguousarray(
        _cached_ransac_triplets(candidate_count, config.ransac_iterations, config.random_seed),
        dtype=np.int64,
    )
    fitter = _get_native_fitter()
    if fitter is None:  # The extension can disappear after import in a long-running process.
        return refine_circle(frame, box_xyxy, config)
    started = time.perf_counter()
    values = fitter.refine_ransac(
        points,
        samples,
        box_center[0],
        box_center[1],
        expected_radius,
        max_box_side,
        config.min_radius_ratio,
        config.max_radius_ratio,
        config.max_center_offset_ratio,
        max(config.inlier_threshold_px, expected_radius * config.inlier_threshold_ratio),
        config.min_inliers,
        config.angle_bins,
        config.min_arc_coverage,
        max(config.max_mean_residual_px, expected_radius * config.max_mean_residual_ratio),
    )
    # Keep the timing call alive in profiles even when the extension is very fast.
    _ = (time.perf_counter() - started) * 1000.0
    mean_residual = values.get("mean_residual_px")
    if mean_residual is not None:
        mean_residual = float(mean_residual)
    contiguous_arc = float(values.get("contiguous_arc_coverage", values["arc_coverage"]))
    edge_strength = float(np.clip(np.median(gradient_norm[candidate_mask]) / 255.0, 0.0, 1.0))
    residual_limit = max(config.max_mean_residual_px, float(values["radius"]) * config.max_mean_residual_ratio)
    residual_score = 0.0 if mean_residual is None else max(0.0, 1.0 - mean_residual / residual_limit)
    inlier_score = min(
        1.0,
        int(values["inlier_count"]) / max(config.min_inliers * 2.0, candidate_count * 0.45),
    )
    quality_score = float(np.clip(
        0.30 * float(values["arc_coverage"])
        + 0.20 * min(1.0, contiguous_arc / max(config.min_contiguous_arc_coverage, 1e-6))
        + 0.25 * residual_score
        + 0.15 * inlier_score
        + 0.10 * edge_strength,
        0.0,
        1.0,
    ))
    success = bool(values["success"]) and contiguous_arc >= config.min_contiguous_arc_coverage
    reason = str(values["reason"]) if success or contiguous_arc >= config.min_contiguous_arc_coverage else "contiguous arc coverage below threshold"
    return CircleRefinement(
        success,
        (float(values["center_x"]), float(values["center_y"])),
        float(values["radius"]),
        float(values["arc_coverage"]),
        mean_residual,
        int(values["inlier_count"]),
        int(values["candidate_count"]),
        reason,
        contiguous_arc,
        edge_strength,
        quality_score if success else 0.0,
        canny_thresholds,
    )


__all__ = ["native_circle_available", "refine_circle_native"]
