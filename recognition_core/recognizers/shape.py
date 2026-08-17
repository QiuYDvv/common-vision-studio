"""圆、矩形、三角形和十字轮廓识别。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..contracts import BoundingBox, RecognitionContext, TargetObservation
from ..interfaces import BaseRecognizer


@dataclass(slots=True)
class ShapeSettings:
    min_area: float = 500.0
    max_area_ratio: float = 0.80
    polygon_epsilon_ratio: float = 0.025
    circle_min_circularity: float = 0.78
    rectangle_max_angle_cosine: float = 0.32


def _right_angle_quality(points: np.ndarray) -> float:
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    cosines: list[float] = []
    for index in range(4):
        previous = values[(index - 1) % 4] - values[index]
        following = values[(index + 1) % 4] - values[index]
        denominator = float(np.linalg.norm(previous) * np.linalg.norm(following))
        cosines.append(abs(float(np.dot(previous, following)) / denominator) if denominator > 0 else 1.0)
    return 1.0 - min(1.0, max(cosines))


class ShapeRecognizer(BaseRecognizer):
    name = "shape"

    def __init__(self, settings: ShapeSettings | None = None) -> None:
        self.settings = settings or ShapeSettings()

    def recognize(self, frame: np.ndarray, context: RecognitionContext) -> list[TargetObservation]:
        gray = context.cache.get("gray")
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            context.cache["gray"] = gray
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        median = float(np.median(blurred))
        lower = max(12, round((1.0 - 0.42) * median))
        upper = max(lower + 20, min(245, round((1.0 + 0.42) * median)))
        edges = cv2.Canny(blurred, lower, upper)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(frame.shape[0] * frame.shape[1])
        targets: list[TargetObservation] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            perimeter = float(cv2.arcLength(contour, True))
            if area < self.settings.min_area or area > frame_area * self.settings.max_area_ratio or perimeter <= 0:
                continue
            approximation = cv2.approxPolyDP(contour, self.settings.polygon_epsilon_ratio * perimeter, True)
            vertices = len(approximation)
            circularity = float(np.clip(4.0 * math.pi * area / (perimeter * perimeter), 0.0, 1.0))
            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            solidity = area / hull_area if hull_area > 0 else 0.0
            convex = bool(cv2.isContourConvex(approximation))
            category: str | None = None
            confidence = 0.0
            if vertices == 3 and convex:
                category = "shape.triangle"
                confidence = min(1.0, 0.65 + 0.35 * solidity)
            elif vertices == 4 and convex:
                angle_quality = _right_angle_quality(approximation)
                if 1.0 - angle_quality <= self.settings.rectangle_max_angle_cosine:
                    category = "shape.rectangle"
                    confidence = min(1.0, 0.55 * angle_quality + 0.45 * solidity)
            elif circularity >= self.settings.circle_min_circularity and vertices >= 6:
                category = "shape.circle"
                confidence = circularity
            else:
                defects_count = 0
                hull_indices = cv2.convexHull(contour, returnPoints=False)
                if hull_indices is not None and len(hull_indices) >= 4 and len(contour) >= 5:
                    defects = cv2.convexityDefects(contour, hull_indices)
                    if defects is not None:
                        depth_threshold = max(3.0, math.sqrt(area) * 0.08) * 256.0
                        defects_count = sum(1 for defect in defects[:, 0] if float(defect[3]) >= depth_threshold)
                x, y, width, height = cv2.boundingRect(contour)
                aspect = width / max(height, 1)
                if defects_count >= 4 and 0.45 <= solidity <= 0.82 and 0.55 <= aspect <= 1.8:
                    category = "shape.cross"
                    confidence = float(np.clip(0.55 + 0.06 * min(defects_count, 6) + 0.15 * (1.0 - abs(1.0 - aspect)), 0.0, 1.0))
            if category is None:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            if width <= 1 or height <= 1:
                continue
            bbox = BoundingBox(float(x), float(y), float(x + width), float(y + height))
            targets.append(TargetObservation(
                category=category,
                center=bbox.center,
                bbox=bbox,
                confidence=confidence,
                pose=None,
                distance_m=None,
                timestamp=context.timestamp,
                recognizer=self.name,
                attributes={
                    "area_px": round(area, 2), "perimeter_px": round(perimeter, 2),
                    "vertices": vertices, "circularity": round(circularity, 4),
                    "solidity": round(solidity, 4),
                    "polygon": np.asarray(approximation).reshape(-1, 2).astype(float).round(2).tolist(),
                    "confidence_kind": "geometry_quality",
                },
            ))
        return targets
