from __future__ import annotations

import threading
from collections import deque

from .transport import ByteTransport


class MockTransport(ByteTransport):
    """不依赖硬件的测试传输；可向rx注入字节并读取tx结果。"""

    def __init__(self) -> None:
        self._open = False
        self._rx = deque()
        self._tx = bytearray()
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def read(self, size: int = 256) -> bytes:
        if not self._open:
            return b""

        output = bytearray()
        with self._lock:
            while self._rx and len(output) < size:
                output.append(self._rx.popleft())
        return bytes(output)

    def write(self, data: bytes) -> int:
        if not self._open:
            raise RuntimeError("MockTransport未打开。")
        with self._lock:
            self._tx.extend(data)
        return len(data)

    def inject_rx(self, data: bytes) -> None:
        with self._lock:
            self._rx.extend(data)

    def take_tx(self) -> bytes:
        with self._lock:
            data = bytes(self._tx)
            self._tx.clear()
        return data
