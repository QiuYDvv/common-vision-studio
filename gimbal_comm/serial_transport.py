from __future__ import annotations

import threading

from .config import GimbalCommConfig
from .transport import ByteTransport


class SerialTransport(ByteTransport):
    """基于pySerial的UART/USB虚拟串口传输实现。"""

    def __init__(self, config: GimbalCommConfig) -> None:
        self.config = config
        self._serial = None
        self._lock = threading.RLock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return bool(self._serial is not None and self._serial.is_open)

    def open(self) -> None:
        with self._lock:
            if self._serial is not None and self._serial.is_open:
                return

            try:
                import serial
            except ImportError as exc:
                raise RuntimeError(
                    "未安装pyserial，请执行：python3 -m pip install pyserial"
                ) from exc

            self._serial = serial.Serial(
                port=self.config.port,
                baudrate=self.config.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=self.config.read_timeout_seconds,
                write_timeout=self.config.write_timeout_seconds,
            )

            # 丢弃打开串口前残留的数据，避免旧帧影响当前控制。
            self._serial.reset_input_buffer()
            self._serial.reset_output_buffer()

    def close(self) -> None:
        with self._lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                finally:
                    self._serial = None

    def read(self, size: int = 256) -> bytes:
        with self._lock:
            serial = self._serial
            if serial is None or not serial.is_open:
                return b""
            return bytes(serial.read(size))

    def write(self, data: bytes) -> int:
        with self._lock:
            serial = self._serial
            if serial is None or not serial.is_open:
                raise RuntimeError("串口尚未打开。")
            # write()将数据交给操作系统串口缓冲区；不在每个高频控制帧后
            # 调用flush()，避免等待物理发送完成而阻塞视觉循环。
            return int(serial.write(data))
