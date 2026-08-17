from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class LaserReferenceSample:
    board_height_px: float
    u: float
    v: float


class LaserReferenceModel:
    def __init__(
        self,
        default_pixel: tuple[float, float] | None = None,
        samples: list[LaserReferenceSample] | None = None,
    ) -> None:
        self.default_pixel = default_pixel
        self.samples = sorted(samples or [], key=lambda item: item.board_height_px)

    @property
    def calibrated(self) -> bool:
        return self.default_pixel is not None or bool(self.samples)

    def add_sample(self, board_height_px: float, pixel: tuple[float, float]) -> None:
        if board_height_px <= 0 or not np.all(np.isfinite(pixel)):
            raise ValueError("激光标定样本无效")
        self.samples.append(LaserReferenceSample(float(board_height_px), float(pixel[0]), float(pixel[1])))
        self.samples.sort(key=lambda item: item.board_height_px)

    def get_reference(self, image_size: tuple[int, int], board_height_px: float | None = None) -> tuple[float, float]:
        width, height = image_size
        if board_height_px is not None and self.samples:
            return self._interpolate(board_height_px)
        if self.default_pixel is not None:
            return self.default_pixel
        return width / 2.0, height / 2.0

    def _interpolate(self, board_height_px: float) -> tuple[float, float]:
        if len(self.samples) == 1:
            sample = self.samples[0]
            return sample.u, sample.v
        heights = np.asarray([item.board_height_px for item in self.samples], dtype=np.float64)
        us = np.asarray([item.u for item in self.samples], dtype=np.float64)
        vs = np.asarray([item.v for item in self.samples], dtype=np.float64)
        query = float(np.clip(board_height_px, heights[0], heights[-1]))
        return float(np.interp(query, heights, us)), float(np.interp(query, heights, vs))

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "default_pixel": list(self.default_pixel) if self.default_pixel is not None else None,
            "samples": [asdict(item) for item in self.samples],
        }
        output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LaserReferenceModel:
        input_path = Path(path)
        if not input_path.exists():
            raise FileNotFoundError(f"找不到激光标定文件：{input_path}")
        data = json.loads(input_path.read_text(encoding="utf-8"))
        default_data = data.get("default_pixel")
        default_pixel = None if default_data is None else (float(default_data[0]), float(default_data[1]))
        samples = [
            LaserReferenceSample(float(item["board_height_px"]), float(item["u"]), float(item["v"]))
            for item in data.get("samples", [])
        ]
        return cls(default_pixel=default_pixel, samples=samples)
