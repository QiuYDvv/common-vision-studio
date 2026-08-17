class GimbalCommError(Exception):
    """通信模块基础异常。"""


class LinkNotConnectedError(GimbalCommError):
    """串口链路尚未连接。"""


class AckTimeoutError(GimbalCommError):
    """等待下位机ACK超时。"""


class NegativeAckError(GimbalCommError):
    """下位机返回非OK ACK。"""

    def __init__(self, sequence: int, status: int) -> None:
        super().__init__(f"命令seq={sequence}被拒绝，ACK状态={status}。")
        self.sequence = sequence
        self.status = status
