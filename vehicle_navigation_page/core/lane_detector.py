"""面向树莓派的引导线中心拟合。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import LineDetectorConfig, PerspectiveConfig
from .contracts import LineEstimate


@dataclass(frozen=True, slots=True)
class LineDetection:
    estimate: LineEstimate
    mask: np.ndarray
    primary_mask: np.ndarray


def _odd(value: int) -> int:
    number = max(1, int(value))
    return number if number % 2 else number + 1


class GuideLineDetector:
    def __init__(self, config: LineDetectorConfig, perspective: PerspectiveConfig) -> None:
        self.config = config
        self.perspective = perspective
        self._coefficients: np.ndarray | None = None
        self._pending_coefficients: np.ndarray | None = None
        self._pending_count = 0

    def reset(self) -> None:
        self._coefficients = None
        self._pending_coefficients = None
        self._pending_count = 0

    def _robust_fit(self, forward: np.ndarray, lateral: np.ndarray) -> tuple[np.ndarray, float, float]:
        degree = min(2, len(forward) - 1)
        coefficients = np.polyfit(forward, lateral, degree)
        for _ in range(self.config.robust_iterations):
            predicted = np.polyval(coefficients, forward)
            absolute = np.abs(lateral - predicted)
            delta = self.config.huber_delta_norm
            weights = np.ones_like(absolute)
            outside = absolute > delta
            weights[outside] = delta / np.maximum(absolute[outside], 1e-9)
            coefficients = np.polyfit(forward, lateral, degree, w=np.sqrt(weights))
        if degree < 2:
            coefficients = np.pad(coefficients, (3 - len(coefficients), 0))
        absolute = np.abs(lateral - np.polyval(coefficients, forward))
        inliers = absolute <= self.config.huber_delta_norm * 1.5
        inlier_ratio = float(np.mean(inliers))
        residual_values = absolute[inliers] if np.any(inliers) else absolute
        residual = float(np.sqrt(np.mean(np.square(residual_values))))
        return coefficients.astype(np.float64), residual, inlier_ratio

    @staticmethod
    def _geometry(coefficients: np.ndarray, lookahead: float) -> tuple[float, float]:
        center = float(np.polyval(coefficients, lookahead))
        slope = float(2 * coefficients[0] * lookahead + coefficients[1])
        return center, math.atan(slope * 0.5)

    def _temporal_filter(self, coefficients: np.ndarray, lookahead: float) -> tuple[np.ndarray, bool]:
        if self._coefficients is None:
            self._coefficients = coefficients
            return coefficients, True
        center, heading = self._geometry(coefficients, lookahead)
        previous_center, previous_heading = self._geometry(self._coefficients, lookahead)
        jumped = (
            abs(center - previous_center) > self.config.max_offset_jump_norm
            or abs(heading - previous_heading) > self.config.max_heading_jump_rad
        )
        if jumped:
            if self._pending_coefficients is not None:
                pending_center, pending_heading = self._geometry(self._pending_coefficients, lookahead)
                consistent = (
                    abs(center - pending_center) <= self.config.max_offset_jump_norm * 0.5
                    and abs(heading - pending_heading) <= self.config.max_heading_jump_rad * 0.5
                )
            else:
                consistent = False
            if consistent:
                self._pending_count += 1
            else:
                self._pending_coefficients = coefficients
                self._pending_count = 1
            if self._pending_count < self.config.jump_confirm_frames:
                return self._coefficients.copy(), False
            self._coefficients = coefficients
            self._pending_coefficients = None
            self._pending_count = 0
            return coefficients, True
        self._pending_coefficients = None
        self._pending_count = 0
        alpha = self.config.temporal_smoothing_alpha
        self._coefficients = alpha * coefficients + (1.0 - alpha) * self._coefficients
        return self._coefficients.copy(), True

    def _candidate_mask(self, gray: np.ndarray, polarity: str) -> np.ndarray:
        mode = cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)
        kernel = np.ones((_odd(self.config.morph_kernel), _odd(self.config.morph_kernel)), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    @staticmethod
    def _mask_score(mask: np.ndarray) -> float:
        occupancy = float(np.count_nonzero(mask)) / max(1, mask.size)
        if occupancy < 0.002 or occupancy > 0.55:
            return -1.0
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        best_span = best_area = 0.0
        for index in range(1, count):
            _, _, _, height, area = stats[index]
            if area > best_area:
                best_area = float(area)
                best_span = float(height) / mask.shape[0]
        return 0.65 * best_span + 0.35 * min(1.0, best_area / max(1.0, mask.size * 0.08))

    def _threshold(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        gray = cv2.GaussianBlur(gray, (_odd(self.config.blur_size), _odd(self.config.blur_size)), 0)
        if self.config.polarity != "auto":
            return self._candidate_mask(gray, self.config.polarity)
        candidates = [self._candidate_mask(gray, value) for value in ("dark", "bright")]
        return max(candidates, key=self._mask_score)

    def _primary_component(self, mask: np.ndarray) -> np.ndarray:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        minimum = mask.size * self.config.min_component_area_ratio
        best_index = 0
        best_score = 0.0
        for index in range(1, count):
            _, _, width, height, area = stats[index]
            if area < minimum:
                continue
            span = height / max(1, mask.shape[0])
            score = float(area) * (0.25 + span * span) * (1.0 + min(width / max(1, mask.shape[1]), 0.4))
            if score > best_score:
                best_index, best_score = index, score
        return np.where(labels == best_index, 255, 0).astype(np.uint8) if best_index else np.zeros_like(mask)

    @staticmethod
    def _clusters(xs: np.ndarray, gap: int) -> list[np.ndarray]:
        if not len(xs):
            return []
        boundaries = np.flatnonzero(np.diff(xs) > gap) + 1
        return [values for values in np.split(xs, boundaries) if len(values)]

    def _samples(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height, width = mask.shape
        band = max(2, height // (self.config.sample_count * 3))
        rows = np.linspace(height - 2, max(1, band), self.config.sample_count).astype(int)
        forward: list[float] = []
        lateral: list[float] = []
        previous = width / 2.0
        for y in rows:
            values = np.flatnonzero(np.any(mask[max(0, y - band):min(height, y + band + 1)] > 0, axis=0))
            clusters = self._clusters(values, max(3, round(width * 0.018)))
            if not clusters:
                continue
            centers = [float(np.mean(cluster)) for cluster in clusters]
            viable = [(abs(center - previous), -len(cluster), center) for center, cluster in zip(centers, clusters)]
            _, _, center = min(viable)
            if forward and abs(center - previous) > width * 0.30:
                continue
            previous = center
            forward.append((height - 1 - y) / max(1, height - 1))
            lateral.append(-(center - width / 2.0) / max(1.0, width / 2.0))
        return np.asarray(forward, np.float64), np.asarray(lateral, np.float64)

    def detect(self, image: np.ndarray) -> LineDetection:
        mask = self._threshold(image)
        primary = self._primary_component(mask)
        forward, lateral = self._samples(primary)
        if len(forward) < self.config.min_samples:
            return LineDetection(LineEstimate(sample_count=len(forward), lookahead_norm=self.config.lookahead_norm), mask, primary)

        coefficients, residual, inlier_ratio = self._robust_fit(forward, lateral)
        coverage = len(forward) / self.config.sample_count
        span = float(np.ptp(forward)) if len(forward) > 1 else 0.0
        fit_score = max(0.0, 1.0 - residual / max(self.config.max_fit_error_norm, 1e-6))
        confidence = min(1.0, 0.35 * coverage + 0.28 * fit_score
                         + 0.17 * min(1.0, span / 0.7) + 0.20 * inlier_ratio)
        detected = confidence >= self.config.confidence_threshold and inlier_ratio >= self.config.min_inlier_ratio

        lookahead = float(self.config.lookahead_norm)
        temporally_stable = False
        if detected:
            coefficients, temporally_stable = self._temporal_filter(coefficients, lookahead)
        center_offset_norm = float(np.polyval(coefficients, lookahead)) if detected else None
        first_derivative = float(2 * coefficients[0] * lookahead + coefficients[1])
        second_derivative = float(2 * coefficients[0])
        width_scale = self.perspective.ground_width_m / 2.0 if self.perspective.metric_valid else 0.5
        depth_scale = self.perspective.ground_depth_m if self.perspective.metric_valid else 1.0
        slope = first_derivative * width_scale / max(depth_scale, 1e-9)
        heading = math.atan(slope) if detected else None
        normalized_curvature = second_derivative * 0.5 / max((1.0 + (first_derivative * 0.5) ** 2) ** 1.5, 1e-9)
        metric_curvature = None
        center_offset_m = None
        if detected and self.perspective.metric_valid:
            center_offset_m = center_offset_norm * self.perspective.ground_width_m / 2.0
            metric_second = second_derivative * width_scale / max(depth_scale * depth_scale, 1e-9)
            metric_curvature = metric_second / max((1.0 + slope * slope) ** 1.5, 1e-9)

        height, width = image.shape[:2]
        path_forward = np.linspace(0.02, 0.98, 32)
        path_lateral = np.polyval(coefficients, path_forward)
        points = tuple(
            (
                float(width / 2.0 - value * width / 2.0),
                float((height - 1) * (1.0 - distance)),
            )
            for distance, value in zip(path_forward, path_lateral)
        ) if detected else ()
        estimate = LineEstimate(
            detected=detected,
            confidence=confidence,
            center_offset_norm=center_offset_norm,
            center_offset_m=center_offset_m,
            heading_error_rad=heading,
            curvature_norm=normalized_curvature if detected else None,
            curvature_per_m=metric_curvature,
            lookahead_norm=lookahead,
            fit_error_norm=residual,
            sample_count=len(forward),
            path_points=points,
            inlier_ratio=inlier_ratio,
            temporally_stable=temporally_stable,
        )
        return LineDetection(estimate, mask, primary)
