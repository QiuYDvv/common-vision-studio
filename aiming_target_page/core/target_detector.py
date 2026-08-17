from __future__ import annotations

import cv2
import numpy as np

from .config import TargetDetectorConfig
from .homography import order_quad_points
from .models import TargetDetection


class TargetDetector:
    """Detect the thick black quadrilateral border of an A4 target."""

    def __init__(self, config: TargetDetectorConfig | None = None) -> None:
        self.config = config or TargetDetectorConfig()
        self.config.validate()

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0 or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("输入必须是非空 BGR uint8 图像")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kernel_size = int(self.config.gaussian_kernel_size)
        if kernel_size > 1:
            if kernel_size % 2 == 0:
                kernel_size += 1
            gray = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
        if self.config.use_otsu:
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        else:
            _, mask = cv2.threshold(gray, self.config.black_threshold, 255, cv2.THRESH_BINARY_INV)
        size = max(1, int(self.config.morphology_kernel_size))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=int(self.config.close_iterations))

    @staticmethod
    def _quad_geometry(corners: np.ndarray) -> tuple[float, float, float]:
        edges = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(edges, axis=1)
        if float(np.min(lengths)) <= 1e-6:
            return 0.0, float("inf"), 0.0
        angles: list[float] = []
        for index in range(4):
            first = corners[index - 1] - corners[index]
            second = corners[(index + 1) % 4] - corners[index]
            cosine = float(np.dot(first, second) / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-9))
            angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
        ratios = (max(lengths[0], lengths[2]) / min(lengths[0], lengths[2]),
                  max(lengths[1], lengths[3]) / min(lengths[1], lengths[3]))
        opposite_ratio = float(max(ratios))
        angle_score = float(np.clip(min(angles) / 75.0, 0.0, 1.0))
        ratio_score = float(np.clip(1.0 / opposite_ratio, 0.0, 1.0))
        return min(angles), opposite_ratio, 0.65 * angle_score + 0.35 * ratio_score

    @staticmethod
    def _edge_contrast(frame: np.ndarray, corners: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edge_lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        thickness = max(2, round(float(np.min(edge_lengths)) * 0.045))
        border_mask = np.zeros_like(gray)
        cv2.polylines(border_mask, [np.rint(corners).astype(np.int32)], True, 255, thickness)
        center = corners.mean(axis=0)
        inner = center + (corners - center) * 0.76
        inner_mask = np.zeros_like(gray)
        cv2.fillConvexPoly(inner_mask, np.rint(inner).astype(np.int32), 255)
        border_values = gray[border_mask > 0]
        inner_values = gray[inner_mask > 0]
        if not len(border_values) or not len(inner_values):
            return 0.0
        return max(0.0, float(np.median(inner_values)) - float(np.median(border_values)))

    def detect(self, frame: np.ndarray) -> TargetDetection:
        mask = self.preprocess(frame)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return TargetDetection(False, None, 0.0, mask, reason="no_contours")

        image_area = float(frame.shape[0] * frame.shape[1])
        hierarchy_array = hierarchy[0] if hierarchy is not None else None
        best_score = -1.0
        best_corners: np.ndarray | None = None
        best_area = 0.0
        best_geometry = 0.0
        best_angle = 0.0
        best_contrast = 0.0
        for index, contour in enumerate(contours):
            area = float(cv2.contourArea(contour))
            area_ratio = area / image_area
            if not self.config.min_area_ratio <= area_ratio <= self.config.max_area_ratio:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 0:
                continue
            approximation = cv2.approxPolyDP(contour, self.config.polygon_epsilon_ratio * perimeter, True)
            if len(approximation) != 4 or not cv2.isContourConvex(approximation):
                continue
            try:
                corners = order_quad_points(approximation.reshape(4, 2))
            except ValueError:
                continue
            rect_width, rect_height = cv2.minAreaRect(contour)[1]
            if rect_width <= 1 or rect_height <= 1:
                continue
            rectangularity = area / (rect_width * rect_height)
            if rectangularity < self.config.min_rectangularity:
                continue
            aspect_ratio = min(rect_width, rect_height) / max(rect_width, rect_height)
            ratio_error = abs(aspect_ratio - self.config.expected_aspect_ratio)
            ratio_score = max(0.0, 1.0 - ratio_error / self.config.aspect_ratio_tolerance)
            min_angle, opposite_ratio, geometry_score = self._quad_geometry(corners)
            if min_angle < self.config.min_corner_angle_deg or opposite_ratio > self.config.max_opposite_edge_ratio:
                continue
            edge_contrast = self._edge_contrast(frame, corners)
            if edge_contrast < self.config.min_edge_contrast:
                continue
            contrast_score = float(np.clip(edge_contrast / 100.0, 0.0, 1.0))
            area_score = min(1.0, area_ratio / max(self.config.min_area_ratio * 5.0, 1e-6))
            has_child = hierarchy_array is not None and int(hierarchy_array[index][2]) >= 0
            score = (0.25 * area_score + 0.22 * float(np.clip(rectangularity, 0.0, 1.0))
                     + 0.18 * ratio_score + 0.20 * geometry_score + 0.15 * contrast_score)
            if has_child:
                score += self.config.hierarchy_bonus
            if score > best_score:
                best_score = score
                best_corners = corners
                best_area = area
                best_geometry = geometry_score
                best_angle = min_angle
                best_contrast = edge_contrast

        if best_corners is None:
            return TargetDetection(False, None, 0.0, mask, reason="quality_gate_failed")
        confidence = float(np.clip(best_score, 0.0, 1.0))
        if confidence < self.config.min_confidence:
            return TargetDetection(
                False, None, confidence, mask, best_area, best_geometry, best_angle, best_contrast,
                "confidence_below_threshold",
            )
        return TargetDetection(
            True, best_corners, confidence, mask, best_area, best_geometry, best_angle, best_contrast, "ok",
        )
