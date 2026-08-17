"""车辆导航调试图像。"""

from __future__ import annotations

import cv2
import numpy as np

from .contracts import NavigationResult
from .lane_detector import LineDetection
from .perspective import PerspectiveView


def _fit_panel(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))))
    panel = np.full((height, width, 3), (25, 30, 36), np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    panel[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return panel


def render_navigation_view(
    original: np.ndarray,
    perspective: PerspectiveView,
    detection: LineDetection,
    result: NavigationResult,
) -> np.ndarray:
    source = original.copy()
    if perspective.source_points is not None:
        cv2.polylines(source, [perspective.source_points.astype(np.int32)], True, (80, 210, 255), 2, cv2.LINE_AA)
    bird = perspective.image.copy()
    overlay = np.zeros_like(bird)
    overlay[detection.mask > 0] = (80, 80, 80)
    bird = cv2.addWeighted(bird, 0.72, overlay, 0.28, 0)
    if result.line.path_points:
        points = np.asarray(result.line.path_points, np.int32).reshape(-1, 1, 2)
        cv2.polylines(bird, [points], False, (70, 230, 120), 3, cv2.LINE_AA)
        lookahead_y = round((bird.shape[0] - 1) * (1.0 - result.line.lookahead_norm))
        nearest = min(result.line.path_points, key=lambda point: abs(point[1] - lookahead_y))
        cv2.drawMarker(bird, (round(nearest[0]), round(nearest[1])), (50, 220, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.line(bird, (bird.shape[1] // 2, bird.shape[0] - 1), (bird.shape[1] // 2, 0), (200, 120, 60), 1)
    if result.events.stop_line and result.events.stop_line_distance_norm is not None:
        y = round((bird.shape[0] - 1) * (1.0 - result.events.stop_line_distance_norm))
        cv2.line(bird, (0, y), (bird.shape[1] - 1, y), (40, 60, 255), 3)

    panel_width = 640
    panel_height = 420
    left = _fit_panel(source, (panel_width, panel_height))
    right = _fit_panel(bird, (panel_width, panel_height))
    canvas = np.hstack((left, right))
    footer = np.full((150, canvas.shape[1], 3), (22, 27, 33), np.uint8)
    line = result.line
    offset = "n/a" if line.center_offset_norm is None else f"{line.center_offset_norm:+.3f} norm"
    heading = "n/a" if line.heading_error_deg is None else f"{line.heading_error_deg:+.2f} deg"
    curvature = "n/a" if line.curvature_norm is None else f"{line.curvature_norm:+.4f}"
    if not result.target.detected:
        target = "none"
    else:
        bearing = "n/a" if result.target.bearing_deg is None else f"{result.target.bearing_deg:+.1f}deg"
        target = f"{result.target.category} bearing={bearing}"
    rows = (
        f"LINE conf={line.confidence:.2f} offset={offset} heading={heading} curvature={curvature}",
        f"EVENT intersection={result.events.intersection} stop={result.events.stop_line} available={','.join(result.events.available_directions) or '-'}",
        f"NAV state={result.navigation.state.value} command={result.navigation.command.value} reason={result.navigation.reason}",
        f"TARGET {target}  control_allowed={result.control_allowed}  {result.processing_ms:.1f}ms",
    )
    for index, text in enumerate(rows):
        cv2.putText(footer, text[:150], (18, 30 + index * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 228, 232), 1, cv2.LINE_AA)
    cv2.putText(canvas, "CAMERA", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 220, 150), 2)
    cv2.putText(canvas, "BIRD VIEW / ROI", (panel_width + 16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 220, 150), 2)
    return np.vstack((canvas, footer))
