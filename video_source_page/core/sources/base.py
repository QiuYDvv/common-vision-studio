"""视频源后端抽象。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..models import SourceFrame, SourceInfo


class SourceError(RuntimeError):
    """Video source operation failed."""


class SourceStalled(SourceError):
    """No valid frame arrived before the watchdog deadline."""


class EndOfSource(SourceError):
    """A finite source reached its normal end."""


class VideoSource(ABC):
    info: SourceInfo | None = None

    @abstractmethod
    def open(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def read(self, timeout_seconds: float) -> SourceFrame:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    def status(self) -> dict[str, Any]:
        return {}
