from __future__ import annotations

import cv2
import numpy as np

from .config import LaserDetectorConfig
from .models import LaserDetection


class LaserDetector:
    def __init__(self, config: LaserDetectorConfig | None = None) -> None:
        self.config = config or LaserDetectorConfig()
        self.config.validate()

    def detect(
        self,
        frame: np.ndarray,
        board_corners: np.ndarray | None,
        expected_pixel: tuple[float, float],
    ) -> LaserDetection:
        if not self.config.enabled:
            return LaserDetection(False, None, 0.0)
        if frame is None or frame.size == 0 or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("输入必须是非空 BGR uint8 图像")

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hue_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for lower_hue, upper_hue in self.config.hue_ranges:
            if lower_hue <= upper_hue:
                lower = np.array([lower_hue, self.config.min_saturation, self.config.min_value], dtype=np.uint8)
                upper = np.array([upper_hue, 255, 255], dtype=np.uint8)
                hue_mask = cv2.bitwise_or(hue_mask, cv2.inRange(hsv, lower, upper))
            else:
                lower_a = np.array([lower_hue, self.config.min_saturation, self.config.min_value], dtype=np.uint8)
                upper_a = np.array([179, 255, 255], dtype=np.uint8)
                lower_b = np.array([0, self.config.min_saturation, self.config.min_value], dtype=np.uint8)
                upper_b = np.array([upper_hue, 255, 255], dtype=np.uint8)
                hue_mask = cv2.bitwise_or(hue_mask, cv2.inRange(hsv, lower_a, upper_a))
                hue_mask = cv2.bitwise_or(hue_mask, cv2.inRange(hsv, lower_b, upper_b))

        value_mask = cv2.inRange(hsv[:, :, 2], self.config.min_value, 255)
        saturation_mask = cv2.inRange(hsv[:, :, 1], self.config.min_saturation, 255)
        mask = cv2.bitwise_and(cv2.bitwise_and(hue_mask, value_mask), saturation_mask)

        if board_corners is not None:
            board_mask = np.zeros_like(mask)
            cv2.fillConvexPoly(board_mask, np.rint(board_corners).astype(np.int32), 255)
            mask = cv2.bitwise_and(mask, board_mask)

        size = max(1, int(self.config.morphology_kernel_size))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        expected = np.asarray(expected_pixel, dtype=np.float32)

        best_score = -1.0
        best_pixel: tuple[float, float] | None = None
        best_area = 0.0
        best_distance: float | None = None
        best_circularity = 0.0
        best_peak = 0.0
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not self.config.min_area_px <= area <= self.config.max_area_px:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            local_mask = np.zeros((height, width), np.uint8)
            shifted = contour - np.asarray([[[x, y]]], np.int32)
            cv2.drawContours(local_mask, [shifted], -1, 255, -1)
            yy, xx = np.nonzero(local_mask)
            if not len(xx):
                continue
            # Brightness-weighted centroid is less biased by bloom/asymmetric
            # thresholding than a binary contour centroid and remains subpixel.
            values = hsv[y:y + height, x:x + width, 2][yy, xx].astype(np.float64)
            weights = np.square(np.maximum(values - self.config.min_value + 1.0, 1.0))
            pixel = np.array([
                x + float(np.average(xx, weights=weights)),
                y + float(np.average(yy, weights=weights)),
            ], dtype=np.float32)
            distance = float(np.linalg.norm(pixel - expected))
            if distance > self.config.max_reference_distance_px:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            circularity = 4.0 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0
            peak = float(np.max(hsv[y:y + height, x:x + width, 2])) if width and height else 0.0
            distance_score = max(0.0, 1.0 - distance / self.config.max_reference_distance_px)
            circularity_score = float(np.clip(circularity, 0.0, 1.0))
            area_center = (self.config.min_area_px + self.config.max_area_px) / 2.0
            area_span = max((self.config.max_area_px - self.config.min_area_px) / 2.0, 1e-6)
            area_score = max(0.0, 1.0 - abs(area - area_center) / area_span)
            peak_score = max(0.0, min(1.0, (peak - self.config.min_value) / max(255 - self.config.min_value, 1)))
            score = 0.55 * distance_score + 0.2 * circularity_score + 0.15 * area_score + 0.1 * peak_score
            if score > best_score:
                best_score = score
                best_pixel = (float(pixel[0]), float(pixel[1]))
                best_area = area
                best_distance = distance
                best_circularity = circularity
                best_peak = peak

        accepted = best_pixel is not None and best_score >= self.config.min_confidence
        return LaserDetection(
            detected=accepted,
            pixel=best_pixel if accepted else None,
            confidence=float(np.clip(best_score, 0.0, 1.0)) if best_pixel is not None else 0.0,
            area_px=best_area,
            mask=mask,
            distance_px=best_distance,
            circularity=best_circularity,
            peak_value=best_peak,
        )
