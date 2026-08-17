"""Shared, deterministic building blocks used by every vision pipeline."""

from .preprocess import (
    PreprocessResult,
    ResolvedRoi,
    apply_clahe,
    apply_gamma,
    gaussian_background_correct,
    preprocess_image,
    reference_background_correct,
    resolve_roi,
    validate_bgr_image,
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
