"""通用视觉目标识别核心。"""

from .contracts import BoundingBox, Point2D, PoseEstimate, RecognitionBatch, RecognitionContext, TargetObservation
from .engine import RecognitionEngine
from .interfaces import BaseRecognizer, RecognizerCapabilities

__all__ = [
    "BaseRecognizer",
    "BoundingBox",
    "Point2D",
    "PoseEstimate",
    "RecognitionBatch",
    "RecognitionContext",
    "RecognitionEngine",
    "RecognizerCapabilities",
    "TargetObservation",
]
