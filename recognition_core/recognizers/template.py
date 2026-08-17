"""配置驱动的多尺度模板匹配。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..contracts import BoundingBox, RecognitionContext, TargetObservation
from ..interfaces import BaseRecognizer, RecognizerCapabilities


@dataclass(frozen=True, slots=True)
class _TemplateAsset:
    category: str
    image_path: Path
    image: np.ndarray
    threshold: float
    scales: tuple[float, ...]
    angles_deg: tuple[float, ...]
    max_matches: int


class TemplateRecognizer(BaseRecognizer):
    name = "template"
    capabilities = RecognizerCapabilities(hot_reload=True)

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._templates: tuple[_TemplateAsset, ...] = ()
        self._errors: list[str] = []
        self.reload()

    @staticmethod
    def _entries(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, dict) and isinstance(payload.get("templates"), list):
            return [value for value in payload["templates"] if isinstance(value, dict)]
        return [payload] if isinstance(payload, dict) else []

    def reload(self) -> dict[str, Any]:
        assets: list[_TemplateAsset] = []
        errors: list[str] = []
        for manifest_path in sorted(self.root.rglob("*.json")):
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                for entry in self._entries(payload):
                    category = str(entry.get("category", "")).strip()
                    relative_image = str(entry.get("image", "")).strip()
                    if not category or not relative_image:
                        raise ValueError("模板必须包含 category 和 image")
                    image_path = (manifest_path.parent / relative_image).resolve()
                    if not image_path.is_relative_to(self.root):
                        raise ValueError("模板图片不能位于模板目录之外")
                    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                    if image is None or image.size == 0:
                        raise ValueError(f"无法读取模板图片 {relative_image}")
                    threshold = float(entry.get("threshold", 0.82))
                    scales = tuple(float(value) for value in entry.get("scales", [1.0]))
                    angles = tuple(float(value) for value in entry.get("angles_deg", [0.0]))
                    max_matches = int(entry.get("max_matches", 3))
                    if (not 0 <= threshold <= 1 or not scales or any(value <= 0 for value in scales)
                            or not angles or any(not np.isfinite(value) or abs(value) > 45 for value in angles)
                            or max_matches <= 0):
                        raise ValueError("模板阈值、尺度、旋转角或最大匹配数无效")
                    assets.append(_TemplateAsset(category, image_path, image, threshold, scales, angles, max_matches))
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                errors.append(f"{manifest_path.name}: {exc}")
        self._templates = tuple(assets)
        self._errors = errors
        return self.health()

    @staticmethod
    def _nms(
        candidates: list[tuple[float, BoundingBox, float, float]], threshold: float = 0.35,
    ) -> list[tuple[float, BoundingBox, float, float]]:
        selected: list[tuple[float, BoundingBox, float, float]] = []
        for candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
            _, bbox, _, _ = candidate
            if all(bbox.intersection_over_union(existing) < threshold for _, existing, _, _ in selected):
                selected.append(candidate)
        return selected

    @staticmethod
    def _rotate(image: np.ndarray, angle_deg: float) -> np.ndarray:
        if abs(angle_deg) < 1e-9:
            return image
        height, width = image.shape
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
        cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
        output_width = max(2, round(height * sine + width * cosine))
        output_height = max(2, round(height * cosine + width * sine))
        matrix[0, 2] += output_width / 2.0 - width / 2.0
        matrix[1, 2] += output_height / 2.0 - height / 2.0
        border = int(np.median(image))
        return cv2.warpAffine(image, matrix, (output_width, output_height), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=border)

    def recognize(self, frame: np.ndarray, context: RecognitionContext) -> list[TargetObservation]:
        gray = context.cache.get("gray")
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            context.cache["gray"] = gray
        targets: list[TargetObservation] = []
        for asset in self._templates:
            candidates: list[tuple[float, BoundingBox, float, float]] = []
            for scale in asset.scales:
                width = max(2, round(asset.image.shape[1] * scale))
                height = max(2, round(asset.image.shape[0] * scale))
                if width > gray.shape[1] or height > gray.shape[0]:
                    continue
                template = cv2.resize(asset.image, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
                for angle in asset.angles_deg:
                    transformed = self._rotate(template, angle)
                    height, width = transformed.shape
                    if width > gray.shape[1] or height > gray.shape[0]:
                        continue
                    result = cv2.matchTemplate(gray, transformed, cv2.TM_CCOEFF_NORMED)
                    if not np.all(np.isfinite(result)):
                        result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
                    maxima = cv2.dilate(result, np.ones((3, 3), np.uint8))
                    rows, columns = np.where((result >= asset.threshold) & (result >= maxima - 1e-7))
                    for y, x in zip(rows, columns):
                        candidates.append((
                            float(result[y, x]), BoundingBox(float(x), float(y), float(x + width), float(y + height)),
                            scale, angle,
                        ))
            for score, bbox, scale, angle in self._nms(candidates)[: asset.max_matches]:
                targets.append(TargetObservation(
                    category=f"template.{asset.category}",
                    center=bbox.center,
                    bbox=bbox,
                    confidence=float(np.clip(score, 0.0, 1.0)),
                    pose=None,
                    distance_m=None,
                    timestamp=context.timestamp,
                    recognizer=self.name,
                    attributes={
                        "template": asset.category,
                        "image": asset.image_path.name,
                        "confidence_kind": "normalized_correlation",
                        "scale": scale,
                        "angle_deg": angle,
                    },
                ))
        return targets

    def health(self) -> dict[str, Any]:
        return {
            "ok": not self._errors,
            "template_count": len(self._templates),
            "root": str(self.root),
            "errors": self._errors,
        }
