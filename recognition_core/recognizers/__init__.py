"""内置通用识别后端。"""

from .character import CharacterRecognizer, CharacterSettings
from .color import ColorRecognizer, ColorSettings
from .fiducial import FiducialRecognizer, FiducialSettings
from .qr import QRRecognizer, QRSettings
from .shape import ShapeRecognizer, ShapeSettings
from .template import TemplateRecognizer
from .yolo import ModelRegistry, YoloRecognizer

__all__ = [
    "CharacterRecognizer",
    "CharacterSettings",
    "ColorRecognizer",
    "ColorSettings",
    "FiducialRecognizer",
    "FiducialSettings",
    "ModelRegistry",
    "QRRecognizer",
    "QRSettings",
    "ShapeRecognizer",
    "ShapeSettings",
    "TemplateRecognizer",
    "YoloRecognizer",
]
