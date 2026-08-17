"""Calibration sample diversity, robust outlier selection and quality gates."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class CalibrationThresholds:
    max_rms_error_px: float = 1.25
    max_mean_error_px: float = 1.0
    max_view_error_px: float = 2.0
    min_grid_coverage: float = 0.25
    min_scale_span: float = 0.08
    min_angle_span_deg: float = 12.0

    def validate(self) -> None:
        values = (
            self.max_rms_error_px,
            self.max_mean_error_px,
            self.max_view_error_px,
            self.min_grid_coverage,
            self.min_scale_span,
            self.min_angle_span_deg,
        )
        if not all(math.isfinite(float(value)) and float(value) >= 0 for value in values):
            raise ValueError("标定质量阈值必须是有限非负数")
        if self.max_rms_error_px <= 0 or self.max_mean_error_px <= 0 or self.max_view_error_px <= 0:
            raise ValueError("标定误差阈值必须大于 0")
        if not 0 <= self.min_grid_coverage <= 1:
            raise ValueError("min_grid_coverage 必须位于 [0, 1]")


@dataclass(frozen=True, slots=True)
class ViewDescriptor:
    name: str
    center_x_norm: float
    center_y_norm: float
    scale: float
    angle_deg: float
    skew: float
    edge_margin_norm: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def _angle_difference(first: float, second: float) -> float:
    difference = abs(float(first) - float(second)) % 180.0
    return min(difference, 180.0 - difference)


def describe_view(
    corners: np.ndarray,
    image_size: tuple[int, int],
    pattern_size: tuple[int, int],
    *,
    name: str = "",
) -> ViewDescriptor:
    width, height = (int(image_size[0]), int(image_size[1]))
    cols, rows = (int(pattern_size[0]), int(pattern_size[1]))
    points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if width <= 0 or height <= 0 or cols < 2 or rows < 2 or len(points) != cols * rows:
        raise ValueError("标定视图尺寸或角点数量无效")
    if not np.all(np.isfinite(points)):
        raise ValueError("标定角点包含非有限值")
    center = points.mean(axis=0)
    hull_area = abs(float(cv2.contourArea(cv2.convexHull(points.astype(np.float32)))))
    scale = math.sqrt(max(0.0, hull_area / max(1.0, float(width * height))))
    horizontal = points[cols - 1] - points[0]
    angle = math.degrees(math.atan2(float(horizontal[1]), float(horizontal[0])))
    while angle >= 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0

    top = float(np.linalg.norm(points[cols - 1] - points[0]))
    bottom = float(np.linalg.norm(points[-1] - points[-cols]))
    left = float(np.linalg.norm(points[-cols] - points[0]))
    right = float(np.linalg.norm(points[-1] - points[cols - 1]))
    ratios = (
        abs(math.log(max(top, 1e-6) / max(bottom, 1e-6))),
        abs(math.log(max(left, 1e-6) / max(right, 1e-6))),
    )
    margin = min(
        float(points[:, 0].min()) / width,
        float(points[:, 1].min()) / height,
        float(width - 1 - points[:, 0].max()) / width,
        float(height - 1 - points[:, 1].max()) / height,
    )
    return ViewDescriptor(
        name=str(name),
        center_x_norm=float(center[0] / width),
        center_y_norm=float(center[1] / height),
        scale=float(scale),
        angle_deg=float(angle),
        skew=float(max(ratios)),
        edge_margin_norm=float(margin),
    )


def duplicate_view(
    candidate: ViewDescriptor,
    existing: ViewDescriptor,
    *,
    center_distance: float = 0.065,
    relative_scale: float = 0.12,
    angle_deg: float = 8.0,
    skew_difference: float = 0.10,
) -> bool:
    center = math.hypot(
        candidate.center_x_norm - existing.center_x_norm,
        candidate.center_y_norm - existing.center_y_norm,
    )
    scale = abs(math.log(max(candidate.scale, 1e-6) / max(existing.scale, 1e-6)))
    return (
        center <= center_distance
        and scale <= relative_scale
        and _angle_difference(candidate.angle_deg, existing.angle_deg) <= angle_deg
        and abs(candidate.skew - existing.skew) <= skew_difference
    )


def find_duplicate_view(candidate: ViewDescriptor, existing: list[ViewDescriptor]) -> ViewDescriptor | None:
    return next((value for value in existing if duplicate_view(candidate, value)), None)


def dataset_quality(
    descriptors: list[ViewDescriptor],
    thresholds: CalibrationThresholds,
) -> dict[str, object]:
    thresholds.validate()
    if not descriptors:
        return {
            "sample_count": 0,
            "grid_coverage": 0.0,
            "scale_span": 0.0,
            "angle_span_deg": 0.0,
            "skew_span": 0.0,
            "edge_view_ratio": 0.0,
            "passed": False,
            "score": 0.0,
            "issues": ["没有有效标定视图"],
            "views": [],
        }
    grid_cols, grid_rows = 4, 3
    occupied = {
        (
            min(grid_cols - 1, max(0, int(value.center_x_norm * grid_cols))),
            min(grid_rows - 1, max(0, int(value.center_y_norm * grid_rows))),
        )
        for value in descriptors
    }
    grid_coverage = len(occupied) / float(grid_cols * grid_rows)
    scales = np.asarray([value.scale for value in descriptors], np.float64)
    angles = np.asarray([value.angle_deg for value in descriptors], np.float64)
    skews = np.asarray([value.skew for value in descriptors], np.float64)
    scale_span = float(np.percentile(scales, 90) - np.percentile(scales, 10)) if len(scales) > 1 else 0.0
    angle_span = float(np.percentile(angles, 90) - np.percentile(angles, 10)) if len(angles) > 1 else 0.0
    skew_span = float(np.percentile(skews, 90) - np.percentile(skews, 10)) if len(skews) > 1 else 0.0
    edge_ratio = sum(
        value.center_x_norm < 0.30
        or value.center_x_norm > 0.70
        or value.center_y_norm < 0.30
        or value.center_y_norm > 0.70
        for value in descriptors
    ) / len(descriptors)
    issues: list[str] = []
    if grid_coverage < thresholds.min_grid_coverage:
        issues.append("棋盘中心位置覆盖不足")
    if scale_span < thresholds.min_scale_span:
        issues.append("棋盘远近/尺度变化不足")
    if angle_span < thresholds.min_angle_span_deg:
        issues.append("棋盘旋转角度变化不足")
    if edge_ratio < 0.25:
        issues.append("缺少靠近画面边缘的标定视图")
    coverage_score = min(1.0, grid_coverage / max(thresholds.min_grid_coverage, 1e-6))
    scale_score = min(1.0, scale_span / max(thresholds.min_scale_span, 1e-6))
    angle_score = min(1.0, angle_span / max(thresholds.min_angle_span_deg, 1e-6))
    edge_score = min(1.0, edge_ratio / 0.25)
    score = 0.35 * coverage_score + 0.25 * scale_score + 0.25 * angle_score + 0.15 * edge_score
    return {
        "sample_count": len(descriptors),
        "grid_coverage": round(grid_coverage, 6),
        "scale_span": round(scale_span, 6),
        "angle_span_deg": round(angle_span, 3),
        "skew_span": round(skew_span, 6),
        "edge_view_ratio": round(edge_ratio, 6),
        "passed": not issues,
        "score": round(score, 6),
        "issues": issues,
        "views": [value.to_dict() for value in descriptors],
    }


def robust_inlier_indices(
    errors: np.ndarray,
    *,
    minimum_count: int,
    max_view_error_px: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    values = np.asarray(errors, dtype=np.float64).reshape(-1)
    if len(values) < minimum_count or minimum_count < 1 or not np.all(np.isfinite(values)):
        raise ValueError("重投影误差数量或数值无效")
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust_sigma = 1.4826 * mad
    statistical = max(median + 0.15, median + 3.5 * robust_sigma)
    threshold = min(float(max_view_error_px), statistical)
    keep = np.flatnonzero(values <= threshold)
    if len(keep) < minimum_count:
        keep = np.argsort(values, kind="stable")[:minimum_count]
    rejected = np.asarray(sorted(set(range(len(values))) - set(int(value) for value in keep)), dtype=np.intp)
    return np.sort(keep.astype(np.intp)), rejected, float(threshold)


def calibration_quality(
    *,
    rms_error: float,
    errors: np.ndarray,
    dataset: dict[str, object],
    thresholds: CalibrationThresholds,
) -> dict[str, object]:
    values = np.asarray(errors, dtype=np.float64).reshape(-1)
    if not len(values):
        raise ValueError("缺少重投影误差")
    mean_error = float(np.mean(values))
    max_error = float(np.max(values))
    issues = list(dataset.get("issues", []))
    if float(rms_error) > thresholds.max_rms_error_px:
        issues.append("RMS 重投影误差超限")
    if mean_error > thresholds.max_mean_error_px:
        issues.append("平均重投影误差超限")
    if max_error > thresholds.max_view_error_px:
        issues.append("单视图最大重投影误差超限")
    error_score = (
        min(1.0, thresholds.max_rms_error_px / max(float(rms_error), 1e-9))
        + min(1.0, thresholds.max_mean_error_px / max(mean_error, 1e-9))
        + min(1.0, thresholds.max_view_error_px / max(max_error, 1e-9))
    ) / 3.0
    score = 0.55 * float(dataset.get("score", 0.0)) + 0.45 * error_score
    passed = not issues
    grade = "A" if passed and score >= 0.90 else "B" if passed else "C" if score >= 0.65 else "D"
    return {
        "passed": passed,
        "control_ready": passed,
        "grade": grade,
        "score": round(score, 6),
        "rms_error_px": round(float(rms_error), 6),
        "mean_error_px": round(mean_error, 6),
        "max_error_px": round(max_error, 6),
        "issues": issues,
        "dataset": dataset,
        "thresholds": asdict(thresholds),
    }


__all__ = [
    "CalibrationThresholds",
    "ViewDescriptor",
    "calibration_quality",
    "dataset_quality",
    "describe_view",
    "duplicate_view",
    "find_duplicate_view",
    "robust_inlier_indices",
]
