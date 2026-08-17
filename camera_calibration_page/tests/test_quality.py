from __future__ import annotations

import numpy as np

from camera_calibration_page.quality import (
    CalibrationThresholds,
    dataset_quality,
    describe_view,
    duplicate_view,
    robust_inlier_indices,
)


def chessboard(
    center: tuple[float, float],
    *,
    scale: float = 30.0,
    angle_deg: float = 0.0,
    pattern: tuple[int, int] = (9, 6),
) -> np.ndarray:
    cols, rows = pattern
    values = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float64)
    values -= values.mean(axis=0)
    angle = np.deg2rad(angle_deg)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return (values @ rotation.T * scale + np.asarray(center)).astype(np.float32).reshape(-1, 1, 2)


def test_nearly_identical_capture_is_duplicate() -> None:
    first = describe_view(chessboard((500, 300)), (1280, 720), (9, 6), name="a")
    second = describe_view(chessboard((505, 304), scale=30.5, angle_deg=2), (1280, 720), (9, 6), name="b")
    different = describe_view(chessboard((850, 420), scale=24, angle_deg=22), (1280, 720), (9, 6), name="c")
    assert duplicate_view(first, second)
    assert not duplicate_view(first, different)


def test_dataset_quality_requires_position_scale_and_angle_diversity() -> None:
    poor = [describe_view(chessboard((620 + i, 350), scale=30), (1280, 720), (9, 6)) for i in range(5)]
    assert not dataset_quality(poor, CalibrationThresholds())["passed"]
    rich = [
        describe_view(chessboard(center, scale=scale, angle_deg=angle), (1280, 720), (9, 6))
        for center, scale, angle in (
            ((260, 170), 18, -25), ((640, 160), 23, -12), ((1010, 190), 28, 5),
            ((230, 530), 34, 18), ((650, 500), 40, 30), ((1030, 510), 46, -35),
        )
    ]
    assert dataset_quality(rich, CalibrationThresholds())["passed"]


def test_robust_error_filter_keeps_minimum_and_rejects_outlier() -> None:
    errors = np.asarray([0.38, 0.42, 0.45, 0.51, 0.49, 3.8])
    keep, rejected, threshold = robust_inlier_indices(errors, minimum_count=5, max_view_error_px=2.0)
    assert keep.tolist() == [0, 1, 2, 3, 4]
    assert rejected.tolist() == [5]
    assert threshold < 2.0
