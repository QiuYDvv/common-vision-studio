from __future__ import annotations

import cv2
import numpy as np

from ball_tracking_page.core.circle_refine import CircleRefineConfig, refine_circle


def test_adaptive_edges_and_geometric_refinement_find_realistic_circle() -> None:
    image = np.full((180, 200, 3), 224, np.uint8)
    cv2.circle(image, (102, 86), 29, (56, 60, 64), -1, cv2.LINE_AA)
    cv2.circle(image, (94, 78), 8, (180, 184, 188), -1, cv2.LINE_AA)
    result = refine_circle(
        image,
        (70, 54, 134, 118),
        CircleRefineConfig(ransac_iterations=300, min_arc_coverage=0.28),
    )
    assert result.success, result.reason
    assert np.linalg.norm(np.asarray(result.center_px) - np.asarray((102.0, 86.0))) < 1.5
    assert abs(result.radius_px - 29.0) < 1.5
    assert result.canny_thresholds is not None
    assert result.contiguous_arc_coverage >= 0.18
    assert result.quality_score >= 0.55


def test_blank_roi_is_rejected_without_inventing_geometry() -> None:
    image = np.full((100, 100, 3), 127, np.uint8)
    result = refine_circle(image, (20, 20, 70, 70))
    assert not result.success
    assert result.quality_score == 0.0
