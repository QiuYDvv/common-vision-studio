from __future__ import annotations

import cv2
import numpy as np

from .models import HomographyResult


def order_quad_points(points: np.ndarray) -> np.ndarray:
    """Return four corners in top-left, top-right, bottom-right, bottom-left order."""
    array = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if not np.all(np.isfinite(array)):
        raise ValueError("角点包含非有限值")
    if np.unique(array, axis=0).shape[0] != 4:
        raise ValueError("四个角点必须互不相同")

    center = array.mean(axis=0)
    angles = np.arctan2(array[:, 1] - center[1], array[:, 0] - center[0])
    ordered = array[np.argsort(angles)]
    top_left = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -top_left, axis=0)

    first_edge = ordered[1] - ordered[0]
    second_edge = ordered[2] - ordered[1]
    cross = float(first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0])
    if abs(float(cross)) < 1e-6:
        raise ValueError("角点不能组成有效四边形")
    if cross < 0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered.astype(np.float32)


def build_board_homography(
    image_corners: np.ndarray,
    board_width_mm: float,
    board_height_mm: float,
    max_condition_number: float = 1e8,
    min_corner_angle_deg: float = 24.0,
    max_opposite_edge_ratio: float = 5.0,
) -> HomographyResult:
    if board_width_mm <= 0 or board_height_mm <= 0:
        raise ValueError("靶纸尺寸必须大于 0")

    try:
        ordered = order_quad_points(image_corners)
    except ValueError:
        return HomographyResult(False, None, None, None)

    area = abs(float(cv2.contourArea(ordered.reshape(-1, 1, 2))))
    edges = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
    if area < 10.0 or float(np.min(edges)) < 2.0:
        return HomographyResult(False, None, None, ordered, area_px=area)
    angles: list[float] = []
    for index in range(4):
        first = ordered[index - 1] - ordered[index]
        second = ordered[(index + 1) % 4] - ordered[index]
        cosine = float(np.dot(first, second) / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-9))
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
    min_angle = min(angles)
    opposite_ratio = float(max(
        max(edges[0], edges[2]) / min(edges[0], edges[2]),
        max(edges[1], edges[3]) / min(edges[1], edges[3]),
    ))
    geometry_score = float(np.clip(
        0.65 * min_angle / 75.0 + 0.35 / max(opposite_ratio, 1.0), 0.0, 1.0,
    ))
    if min_angle < min_corner_angle_deg or opposite_ratio > max_opposite_edge_ratio:
        return HomographyResult(
            False, None, None, ordered, area_px=area, geometry_score=geometry_score,
            min_corner_angle_deg=min_angle, max_opposite_edge_ratio=opposite_ratio,
        )

    board_corners = np.array(
        [[0.0, 0.0], [board_width_mm, 0.0], [board_width_mm, board_height_mm], [0.0, board_height_mm]],
        dtype=np.float32,
    )
    image_to_board = cv2.getPerspectiveTransform(ordered, board_corners)
    board_to_image = cv2.getPerspectiveTransform(board_corners, ordered)
    if not np.all(np.isfinite(image_to_board)) or not np.all(np.isfinite(board_to_image)):
        return HomographyResult(False, None, None, ordered, area_px=area)

    condition = max(float(np.linalg.cond(image_to_board)), float(np.linalg.cond(board_to_image)))
    valid = np.isfinite(condition) and condition <= max_condition_number
    return HomographyResult(
        valid=bool(valid),
        image_to_board=image_to_board if valid else None,
        board_to_image=board_to_image if valid else None,
        ordered_corners=ordered,
        condition_number=condition,
        area_px=area,
        geometry_score=geometry_score,
        min_corner_angle_deg=min_angle,
        max_opposite_edge_ratio=opposite_ratio,
    )


def board_to_image_points(points_mm: np.ndarray, board_to_image: np.ndarray) -> np.ndarray:
    points = np.asarray(points_mm, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, board_to_image).reshape(-1, 2)


def image_to_board_points(points_px: np.ndarray, image_to_board: np.ndarray) -> np.ndarray:
    points = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, image_to_board).reshape(-1, 2)


def estimate_board_height_px(ordered_corners: np.ndarray) -> float:
    corners = order_quad_points(ordered_corners)
    return float((np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1])) / 2.0)
