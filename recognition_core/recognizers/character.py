"""适合树莓派的单字符模板识别基线。"""

from __future__ import annotations

import string
from dataclasses import dataclass

import cv2
import numpy as np

from ..contracts import BoundingBox, RecognitionContext, TargetObservation
from ..interfaces import BaseRecognizer


@dataclass(slots=True)
class CharacterSettings:
    alphabet: str = string.digits + string.ascii_uppercase
    min_area: float = 160.0
    min_height: int = 18
    max_area_ratio: float = 0.45
    confidence_threshold: float = 0.52
    output_width: int = 32
    output_height: int = 40
    template_angles_deg: tuple[float, ...] = (-8.0, 0.0, 8.0)
    min_class_margin: float = 0.08


def _normalize_glyph(image: np.ndarray, width: int, height: int) -> np.ndarray:
    values = np.asarray(image, dtype=np.uint8)
    points = cv2.findNonZero(values)
    if points is None:
        return np.zeros((height, width), dtype=np.uint8)
    x, y, crop_width, crop_height = cv2.boundingRect(points)
    crop = values[y : y + crop_height, x : x + crop_width]
    scale = min((width - 4) / max(crop_width, 1), (height - 4) / max(crop_height, 1))
    resized = cv2.resize(crop, (max(1, round(crop_width * scale)), max(1, round(crop_height * scale))), interpolation=cv2.INTER_AREA)
    output = np.zeros((height, width), dtype=np.uint8)
    offset_x = (width - resized.shape[1]) // 2
    offset_y = (height - resized.shape[0]) // 2
    output[offset_y : offset_y + resized.shape[0], offset_x : offset_x + resized.shape[1]] = resized
    return output


class CharacterRecognizer(BaseRecognizer):
    name = "character"

    def __init__(self, settings: CharacterSettings | None = None) -> None:
        self.settings = settings or CharacterSettings()
        if not self.settings.alphabet or not 0 <= self.settings.confidence_threshold <= 1:
            raise ValueError("字符集或置信度阈值无效")
        if not self.settings.template_angles_deg or any(abs(value) > 20 for value in self.settings.template_angles_deg):
            raise ValueError("字符模板旋转角无效")
        if not 0 <= self.settings.min_class_margin <= 1:
            raise ValueError("字符类别间隔无效")
        self._templates = self._build_templates()

    def _build_templates(self) -> dict[str, tuple[np.ndarray, ...]]:
        result: dict[str, tuple[np.ndarray, ...]] = {}
        for character in self.settings.alphabet:
            variants: list[np.ndarray] = []
            for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
                for thickness in (2, 3):
                    canvas = np.zeros((72, 64), dtype=np.uint8)
                    scale = 1.8
                    (text_width, text_height), baseline = cv2.getTextSize(character, font, scale, thickness)
                    origin = ((canvas.shape[1] - text_width) // 2, (canvas.shape[0] + text_height - baseline) // 2)
                    cv2.putText(canvas, character, origin, font, scale, 255, thickness, cv2.LINE_AA)
                    _, binary = cv2.threshold(canvas, 80, 255, cv2.THRESH_BINARY)
                    normalized = _normalize_glyph(binary, self.settings.output_width, self.settings.output_height)
                    center = ((self.settings.output_width - 1) / 2.0, (self.settings.output_height - 1) / 2.0)
                    for angle in self.settings.template_angles_deg:
                        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                        variants.append(cv2.warpAffine(
                            normalized, matrix, (self.settings.output_width, self.settings.output_height),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                        ))
            result[character] = tuple(variants)
        return result

    @staticmethod
    def _similarity(first: np.ndarray, second: np.ndarray) -> float:
        a = first.astype(np.float32).reshape(-1) / 255.0
        b = second.astype(np.float32).reshape(-1) / 255.0
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denominator) if denominator > 0 else 0.0

    def recognize(self, frame: np.ndarray, context: RecognitionContext) -> list[TargetObservation]:
        gray = context.cache.get("gray")
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            context.cache["gray"] = gray
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(frame.shape[0] * frame.shape[1])
        candidates: list[TargetObservation] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            x, y, width, height = cv2.boundingRect(contour)
            if area < self.settings.min_area or area > frame_area * self.settings.max_area_ratio or height < self.settings.min_height:
                continue
            if width <= 2 or height <= 2 or width / height > 1.6 or width / height < 0.10:
                continue
            glyph = _normalize_glyph(binary[y : y + height, x : x + width], self.settings.output_width, self.settings.output_height)
            scores = {
                character: max(self._similarity(glyph, template) for template in templates)
                for character, templates in self._templates.items()
            }
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            character, similarity = ranked[0]
            runner_up, runner_up_score = ranked[1] if len(ranked) > 1 else (None, 0.0)
            margin = similarity - runner_up_score
            if similarity < self.settings.confidence_threshold or margin < self.settings.min_class_margin:
                continue
            confidence = float(np.clip(similarity * min(1.0, margin / max(self.settings.min_class_margin * 2.0, 1e-6)), 0.0, 1.0))
            bbox = BoundingBox(float(x), float(y), float(x + width), float(y + height))
            candidates.append(TargetObservation(
                category=f"character.{character}",
                center=bbox.center,
                bbox=bbox,
                confidence=confidence,
                pose=None,
                distance_m=None,
                timestamp=context.timestamp,
                recognizer=self.name,
                attributes={
                    "text": character, "confidence_kind": "glyph_cosine_with_class_margin",
                    "similarity": round(float(similarity), 4), "runner_up": runner_up,
                    "class_margin": round(float(margin), 4), "area_px": round(area, 2),
                },
            ))
        candidates.sort(key=lambda item: item.center.x)
        if len(candidates) >= 2:
            boxes = [item.bbox for item in candidates]
            aggregate = BoundingBox(min(box.x_min for box in boxes), min(box.y_min for box in boxes), max(box.x_max for box in boxes), max(box.y_max for box in boxes))
            text = "".join(str(item.attributes["text"]) for item in candidates)
            candidates.append(TargetObservation(
                category="text_line",
                center=aggregate.center,
                bbox=aggregate,
                confidence=float(np.mean([item.confidence for item in candidates])),
                pose=None,
                distance_m=None,
                timestamp=context.timestamp,
                recognizer=self.name,
                attributes={"text": text, "character_count": len(text)},
            ))
        return candidates

    def health(self) -> dict[str, object]:
        return {"ok": True, "mode": "builtin_glyph_templates", "alphabet_size": len(self._templates)}
