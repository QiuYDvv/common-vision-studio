"""HSV 色块和颜色顺序识别。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..contracts import BoundingBox, RecognitionContext, TargetObservation
from ..interfaces import BaseRecognizer

DEFAULT_RANGES: dict[str, tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]] = {
    "red": (((0, 90, 60), (10, 255, 255)), ((170, 90, 60), (179, 255, 255))),
    "orange": (((11, 90, 70), (24, 255, 255)),),
    "yellow": (((25, 80, 70), (36, 255, 255)),),
    "green": (((37, 55, 45), (88, 255, 255)),),
    "blue": (((89, 65, 45), (132, 255, 255)),),
    "purple": (((133, 55, 45), (169, 255, 255)),),
}


@dataclass(slots=True)
class ColorSettings:
    min_area: float = 300.0
    max_area_ratio: float = 0.85
    morphology_kernel: int = 5
    sequence_axis: str = "x"
    sequence_min_blocks: int = 2
    ranges: dict[str, tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]] = field(
        default_factory=lambda: DEFAULT_RANGES.copy()
    )


class ColorRecognizer(BaseRecognizer):
    name = "color"

    def __init__(self, settings: ColorSettings | None = None) -> None:
        self.settings = settings or ColorSettings()
        if self.settings.sequence_axis not in {"x", "y"}:
            raise ValueError("颜色顺序方向必须是 x 或 y")

    @staticmethod
    def _mask(hsv: np.ndarray, ranges: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]) -> np.ndarray:
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.asarray(lower, np.uint8), np.asarray(upper, np.uint8)))
        return mask

    def recognize(self, frame: np.ndarray, context: RecognitionContext) -> list[TargetObservation]:
        hsv = context.cache.get("hsv")
        if hsv is None:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            context.cache["hsv"] = hsv
        kernel_size = max(1, int(self.settings.morphology_kernel))
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        frame_area = float(frame.shape[0] * frame.shape[1])
        targets: list[TargetObservation] = []
        blocks: list[tuple[TargetObservation, np.ndarray]] = []
        for color_name, ranges in self.settings.ranges.items():
            mask = self._mask(hsv, ranges)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < self.settings.min_area or area > frame_area * self.settings.max_area_ratio:
                    continue
                x, y, width, height = cv2.boundingRect(contour)
                if width <= 1 or height <= 1:
                    continue
                roi = mask[y : y + height, x : x + width]
                fill_ratio = min(1.0, area / max(float(width * height), 1.0))
                saturation = float(hsv[y : y + height, x : x + width, 1][roi > 0].mean() / 255.0) if np.any(roi) else 0.0
                confidence = float(np.clip(0.55 * fill_ratio + 0.45 * saturation, 0.0, 1.0))
                bbox = BoundingBox(float(x), float(y), float(x + width), float(y + height))
                target = TargetObservation(
                    category=f"color.{color_name}",
                    center=bbox.center,
                    bbox=bbox,
                    confidence=confidence,
                    pose=None,
                    distance_m=None,
                    timestamp=context.timestamp,
                    recognizer=self.name,
                    attributes={
                        "color": color_name,
                        "area_px": round(area, 2),
                        "fill_ratio": round(fill_ratio, 4),
                        "confidence_kind": "color_purity",
                    },
                )
                targets.append(target)
                blocks.append((target, contour))

        if len(blocks) >= self.settings.sequence_min_blocks:
            coordinate = (lambda item: item[0].center.x) if self.settings.sequence_axis == "x" else (lambda item: item[0].center.y)
            ordered = sorted(blocks, key=coordinate)
            boxes = [item[0].bbox for item in ordered]
            aggregate = BoundingBox(
                min(box.x_min for box in boxes), min(box.y_min for box in boxes),
                max(box.x_max for box in boxes), max(box.y_max for box in boxes),
            )
            order = [item[0].attributes["color"] for item in ordered]
            targets.append(TargetObservation(
                category="color_sequence",
                center=aggregate.center,
                bbox=aggregate,
                confidence=float(np.mean([item[0].confidence for item in ordered])),
                pose=None,
                distance_m=None,
                timestamp=context.timestamp,
                recognizer=self.name,
                attributes={"order": order, "axis": self.settings.sequence_axis, "block_count": len(order)},
            ))
        return targets

    def health(self) -> dict[str, Any]:
        return {"ok": True, "colors": list(self.settings.ranges), "sequence_axis": self.settings.sequence_axis}
