"""One ordered preprocessing implementation for live, desktop and replay paths.

The public convention is deliberately explicit: ``gamma < 1`` brightens and
``gamma > 1`` darkens.  Older project modules used both ``gamma`` and
``1 / gamma``; keeping the operation here prevents those paths from silently
producing different images for the same saved profile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class ResolvedRoi:
    enabled: bool
    x: int
    y: int
    width: int
    height: int
    source_width: int
    source_height: int

    @property
    def offset_xy(self) -> tuple[int, int]:
        return self.x, self.y

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "enabled": self.enabled,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class PreprocessResult:
    frame: np.ndarray
    roi: ResolvedRoi
    stages: dict[str, np.ndarray]

    @property
    def offset_xy(self) -> tuple[int, int]:
        return self.roi.offset_xy


def validate_bgr_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("预处理输入必须是非空 numpy.ndarray")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("预处理输入必须是 BGR uint8 图像")
    return image


def resolve_roi(
    image: np.ndarray,
    *,
    enabled: bool,
    x: int = 0,
    y: int = 0,
    width: int = 0,
    height: int = 0,
) -> ResolvedRoi:
    validate_bgr_image(image)
    source_height, source_width = image.shape[:2]
    if not enabled:
        return ResolvedRoi(False, 0, 0, source_width, source_height, source_width, source_height)
    values = (int(x), int(y), int(width), int(height))
    if any(value < 0 for value in values):
        raise ValueError("ROI 参数不能为负数")
    roi_x, roi_y = values[:2]
    roi_width = values[2] or source_width - roi_x
    roi_height = values[3] or source_height - roi_y
    if (
        roi_x >= source_width
        or roi_y >= source_height
        or roi_width <= 0
        or roi_height <= 0
        or roi_x + roi_width > source_width
        or roi_y + roi_height > source_height
    ):
        raise ValueError(
            f"ROI ({roi_x}, {roi_y}, {roi_width}, {roi_height}) "
            f"超出图像范围 {source_width} x {source_height}"
        )
    return ResolvedRoi(True, roi_x, roi_y, roi_width, roi_height, source_width, source_height)


def _replace_luminance(image: np.ndarray, luminance: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(validate_bgr_image(image), cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = np.clip(luminance, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gaussian_background_correct(image: np.ndarray, sigma: float, offset: float = 0.0) -> np.ndarray:
    if not np.isfinite(float(sigma)) or float(sigma) <= 0:
        raise ValueError("background_sigma 必须是有限正数")
    if not np.isfinite(float(offset)):
        raise ValueError("background_offset 必须是有限数")
    lab = cv2.cvtColor(validate_bgr_image(image), cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    estimate = cv2.GaussianBlur(luminance, (0, 0), float(sigma))
    corrected = luminance - estimate + float(estimate.mean()) + float(offset)
    return _replace_luminance(image, corrected)


def reference_background_correct(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source = validate_bgr_image(image)
    background = validate_bgr_image(reference)
    if background.shape[:2] != source.shape[:2]:
        background = cv2.resize(background, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_AREA)
    source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB)
    reference_lab = cv2.cvtColor(background, cv2.COLOR_BGR2LAB)
    source_luminance = source_lab[:, :, 0].astype(np.float32)
    reference_luminance = np.maximum(reference_lab[:, :, 0].astype(np.float32), 1.0)
    corrected = source_luminance * (float(np.median(reference_luminance)) / reference_luminance)
    return _replace_luminance(source, corrected)


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    validate_bgr_image(image)
    value = float(gamma)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("gamma 必须是有限正数")
    if abs(value - 1.0) <= 1e-9:
        return image.copy()
    table = np.asarray(
        [np.clip((item / 255.0) ** value * 255.0, 0, 255) for item in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, table)


def apply_clahe(image: np.ndarray, clip_limit: float, grid_size: int) -> np.ndarray:
    validate_bgr_image(image)
    clip = float(clip_limit)
    grid = int(grid_size)
    if not np.isfinite(clip) or clip <= 0 or grid < 2:
        raise ValueError("CLAHE 参数无效")
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    enhancer = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[:, :, 0] = enhancer.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess_image(
    image: np.ndarray,
    *,
    roi_enabled: bool = False,
    roi_x: int = 0,
    roi_y: int = 0,
    roi_width: int = 0,
    roi_height: int = 0,
    background_mode: Literal["none", "gaussian", "reference"] = "none",
    background_sigma: float = 21.0,
    background_offset: float = 0.0,
    background_reference: np.ndarray | None = None,
    gamma: float | None = None,
    clahe: tuple[float, int] | None = None,
    preserve_canvas: bool = False,
) -> PreprocessResult:
    """Apply ROI -> illumination correction -> gamma -> CLAHE.

    ``preserve_canvas`` is used by algorithms whose output coordinates must
    remain in the original image frame.  Detection-only pipelines normally
    return the cropped ROI and use ``offset_xy`` to restore raw coordinates.
    """

    source = validate_bgr_image(image)
    roi = resolve_roi(
        source,
        enabled=roi_enabled,
        x=roi_x,
        y=roi_y,
        width=roi_width,
        height=roi_height,
    )
    cropped = source[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width].copy()
    if background_mode == "none":
        background = cropped.copy()
    elif background_mode == "gaussian":
        background = gaussian_background_correct(cropped, background_sigma, background_offset)
    elif background_mode == "reference":
        if background_reference is None:
            raise ValueError("reference 背景校正需要背景图")
        background = reference_background_correct(cropped, background_reference)
    else:
        raise ValueError("background_mode 必须是 none、gaussian 或 reference")
    gamma_frame = background.copy() if gamma is None else apply_gamma(background, gamma)
    output = gamma_frame.copy() if clahe is None else apply_clahe(gamma_frame, clahe[0], clahe[1])

    if preserve_canvas:
        final = source.copy()
        final[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width] = output
    else:
        final = output
    return PreprocessResult(
        frame=final,
        roi=roi,
        stages={
            "input": cropped,
            "background": background,
            "gamma": gamma_frame,
            "clahe": output,
            "output": output,
        },
    )


__all__ = [
    "PreprocessResult",
    "ResolvedRoi",
    "apply_clahe",
    "apply_gamma",
    "gaussian_background_correct",
    "preprocess_image",
    "reference_background_correct",
    "resolve_roi",
    "validate_bgr_image",
]
