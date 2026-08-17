"""识别后端接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from .contracts import RecognitionContext, TargetObservation


@dataclass(frozen=True, slots=True)
class RecognizerCapabilities:
    pose: bool = False
    distance: bool = False
    hot_reload: bool = False
    requires_calibration: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {
            "pose": self.pose,
            "distance": self.distance,
            "hot_reload": self.hot_reload,
            "requires_calibration": self.requires_calibration,
        }


class BaseRecognizer(ABC):
    name: str
    capabilities = RecognizerCapabilities()

    @abstractmethod
    def recognize(self, frame: np.ndarray, context: RecognitionContext) -> list[TargetObservation]:
        """识别单帧并返回统一目标。"""

    def health(self) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        return None
