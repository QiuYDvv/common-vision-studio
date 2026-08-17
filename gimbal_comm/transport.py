from __future__ import annotations

from abc import ABC, abstractmethod


class ByteTransport(ABC):
    """通信字节传输抽象接口，协议层不直接依赖pySerial。"""

    @property
    @abstractmethod
    def is_open(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def open(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def read(self, size: int = 256) -> bytes:
        raise NotImplementedError

    @abstractmethod
    def write(self, data: bytes) -> int:
        raise NotImplementedError
