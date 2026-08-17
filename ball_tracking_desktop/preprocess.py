"""Compact, ordered preprocessing pipeline for the desktop runner."""

from __future__ import annotations

import cv2
import numpy as np

from vision_core.preprocess import PreprocessResult, preprocess_image

from .config import PreprocessConfig, resolve_path


class ImagePreprocessor:
    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config
        self._background: np.ndarray | None = None
        if config.background_enabled:
            path = resolve_path(config.background_path)
            if not path.is_file():
                raise FileNotFoundError(f"background image not found: {path}")
            self._background = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if self._background is None:
                raise ValueError(f"unable to read background image: {path}")

    def apply(self, image: np.ndarray) -> PreprocessResult:
        config = self.config
        return preprocess_image(
            image,
            roi_enabled=config.roi_enabled,
            roi_x=config.roi_x,
            roi_y=config.roi_y,
            roi_width=config.roi_width,
            roi_height=config.roi_height,
            background_mode="reference" if config.background_enabled else "none",
            background_reference=self._background,
            gamma=config.gamma if config.gamma_enabled else None,
            clahe=(config.clahe_clip_limit, config.clahe_tile_grid) if config.clahe_enabled else None,
        )


__all__ = ["ImagePreprocessor", "PreprocessResult"]
