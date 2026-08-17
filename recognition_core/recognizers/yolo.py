"""YOLO 模型注册、预热和原子替换。"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import BoundingBox, RecognitionContext, TargetObservation
from ..interfaces import BaseRecognizer, RecognizerCapabilities


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    path: Path
    backend: str
    task: str
    labels: tuple[str, ...]
    image_size: int
    confidence: float
    iou: float
    max_detections: int
    decoder: str
    manifest_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "path": str(self.path),
            "backend": self.backend,
            "task": self.task,
            "labels": list(self.labels),
            "image_size": self.image_size,
            "confidence": self.confidence,
            "iou": self.iou,
            "max_detections": self.max_detections,
            "decoder": self.decoder,
        }


class ModelRegistry:
    def __init__(self, roots: list[str | Path]) -> None:
        self.roots = tuple(Path(root).resolve() for root in roots)
        for root in self.roots:
            root.mkdir(parents=True, exist_ok=True)
        self.models: dict[str, ModelSpec] = {}
        self.errors: list[str] = []
        self.reload()

    @staticmethod
    def _safe_id(value: Any) -> str:
        model_id = str(value).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", model_id):
            raise ValueError("模型 ID 只能包含字母、数字、点、下划线和短横线")
        return model_id

    @staticmethod
    def _spec_from_manifest(manifest_path: Path) -> ModelSpec:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("模型清单必须是 JSON 对象")
        model_id = ModelRegistry._safe_id(payload.get("id", manifest_path.parent.name))
        model_path = (manifest_path.parent / str(payload.get("model_path", "."))).resolve()
        if not model_path.is_relative_to(manifest_path.parent.resolve()):
            raise ValueError("模型路径不能位于清单目录之外")
        backend = str(payload.get("backend", "cpp")).lower()
        task = str(payload.get("task", "detect")).lower()
        labels = tuple(str(value) for value in payload.get("labels", []))
        image_size = int(payload.get("image_size", 512))
        confidence = float(payload.get("confidence", 0.35))
        iou = float(payload.get("iou", 0.7))
        max_detections = int(payload.get("max_detections", 100))
        decoder = str(payload.get("decoder", "ultralytics_detect"))
        if backend not in {"cpp", "ultralytics"} or task != "detect":
            raise ValueError("当前仅支持 cpp/ultralytics 检测模型")
        if image_size <= 0 or max_detections <= 0 or not 0 <= confidence <= 1 or not 0 <= iou <= 1:
            raise ValueError("模型推理参数无效")
        return ModelSpec(model_id, model_path, backend, task, labels, image_size, confidence, iou, max_detections, decoder, manifest_path)

    @staticmethod
    def _legacy_spec(model_path: Path) -> ModelSpec:
        return ModelSpec(
            model_id=ModelRegistry._safe_id(model_path.name),
            path=model_path.resolve(), backend="cpp", task="detect", labels=("target",),
            image_size=512, confidence=0.35, iou=0.70, max_detections=100,
            decoder="ultralytics_detect", manifest_path=None,
        )

    def reload(self) -> dict[str, Any]:
        models: dict[str, ModelSpec] = {}
        errors: list[str] = []
        for root in self.roots:
            manifests = sorted(root.glob("*/manifest.json"))
            manifest_dirs = {path.parent.resolve() for path in manifests}
            for manifest in manifests:
                try:
                    spec = self._spec_from_manifest(manifest)
                    if spec.model_id in models:
                        raise ValueError(f"模型 ID 重复：{spec.model_id}")
                    models[spec.model_id] = spec
                except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                    errors.append(f"{manifest}: {exc}")
            for candidate in sorted(root.iterdir()):
                if not candidate.is_dir() or candidate.resolve() in manifest_dirs:
                    continue
                if (candidate / "model.ncnn.param").is_file() and (candidate / "model.ncnn.bin").is_file():
                    try:
                        spec = self._legacy_spec(candidate)
                        models.setdefault(spec.model_id, spec)
                    except ValueError as exc:
                        errors.append(f"{candidate}: {exc}")
        self.models = models
        self.errors = errors
        return self.to_dict()

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self.models[model_id]
        except KeyError as exc:
            raise ValueError(f"未注册模型：{model_id}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {"models": [spec.to_dict() for spec in self.models.values()], "errors": self.errors}


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class YoloRecognizer(BaseRecognizer):
    name = "yolo"
    capabilities = RecognizerCapabilities(hot_reload=True)

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        threads: int = 2,
        loader: Callable[[ModelSpec, int], Any] | None = None,
    ) -> None:
        self.registry = registry
        self.threads = max(1, int(threads))
        self._loader = loader or self._default_loader
        self._model: Any | None = None
        self._spec: ModelSpec | None = None
        self._lock = threading.RLock()
        self._last_error: str | None = None

    @staticmethod
    def _default_loader(spec: ModelSpec, threads: int) -> Any:
        if spec.backend == "cpp":
            from ball_tracking_page.core.ncnn_backend import CppNcnnBackend

            return CppNcnnBackend(spec.path, threads=threads)
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("尚未安装 Ultralytics") from exc
        return YOLO(str(spec.path), task=spec.task)

    @staticmethod
    def _predict(model: Any, spec: ModelSpec, frame: np.ndarray) -> Any:
        results = model.predict(
            source=frame,
            imgsz=spec.image_size,
            conf=spec.confidence,
            iou=spec.iou,
            classes=None,
            max_det=spec.max_detections,
            verbose=False,
        )
        if not results:
            raise RuntimeError("模型未返回推理结果")
        return results[0]

    def activate(self, model_id: str, *, warmup_shape: tuple[int, int] = (360, 640)) -> dict[str, Any]:
        spec = self.registry.get(model_id)
        candidate = self._loader(spec, self.threads)
        height, width = int(warmup_shape[0]), int(warmup_shape[1])
        if min(height, width) <= 0:
            raise ValueError("预热图像尺寸无效")
        self._predict(candidate, spec, np.zeros((height, width, 3), dtype=np.uint8))
        with self._lock:
            self._model = candidate
            self._spec = spec
            self._last_error = None
        return self.health()

    def deactivate(self) -> None:
        with self._lock:
            self._model = None
            self._spec = None

    @staticmethod
    def _label(spec: ModelSpec, prediction: Any, class_id: int) -> str:
        if 0 <= class_id < len(spec.labels):
            return spec.labels[class_id]
        names = getattr(prediction, "names", None)
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)

    @staticmethod
    def _category(label: str) -> str:
        value = re.sub(r"[^0-9A-Za-z_.-]+", "_", label.strip()).strip("_").lower()
        return f"yolo.{value or 'unknown'}"

    def recognize(self, frame: np.ndarray, context: RecognitionContext) -> list[TargetObservation]:
        with self._lock:
            model, spec = self._model, self._spec
        if model is None or spec is None:
            return []
        try:
            prediction = self._predict(model, spec, frame)
            boxes_object = getattr(prediction, "boxes", None)
            if boxes_object is None or len(boxes_object) == 0:
                self._last_error = None
                return []
            boxes = _to_numpy(boxes_object.xyxy).reshape(-1, 4)
            confidences = _to_numpy(boxes_object.conf).reshape(-1)
            classes = _to_numpy(boxes_object.cls).reshape(-1)
            targets: list[TargetObservation] = []
            for box_values, confidence, class_value in zip(boxes, confidences, classes):
                x_min, y_min, x_max, y_max = (float(value) for value in box_values)
                if x_max <= x_min or y_max <= y_min:
                    continue
                class_id = int(round(float(class_value)))
                label = self._label(spec, prediction, class_id)
                bbox = BoundingBox(x_min, y_min, x_max, y_max)
                targets.append(TargetObservation(
                    category=self._category(label), center=bbox.center, bbox=bbox,
                    confidence=float(np.clip(float(confidence), 0.0, 1.0)),
                    pose=None, distance_m=None, timestamp=context.timestamp, recognizer=self.name,
                    attributes={
                        "model_id": spec.model_id, "class_id": class_id, "label": label,
                        "backend": spec.backend, "decoder": spec.decoder,
                        "confidence_kind": "model_probability",
                    },
                ))
            self._last_error = None
            return targets
        except Exception as exc:
            self._last_error = str(exc)
            raise

    def health(self) -> dict[str, Any]:
        with self._lock:
            spec = self._spec
        return {
            "ok": self._last_error is None,
            "active_model": None if spec is None else spec.model_id,
            "backend": None if spec is None else spec.backend,
            "last_error": self._last_error,
            "registered_models": len(self.registry.models),
        }
