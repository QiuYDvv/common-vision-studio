# gimbal_comm 测试

测试覆盖协议编解码、生产客户端容错、ACK 统计、短写/重连、Python/C 黄金帧和 C 宿主夹具。

本目录包含不依赖真实串口或 MCU 的 Python 单元测试。测试使用标准库
`unittest` 和 `MockTransport`，主要验证协议编解码、增量解析与客户端非阻塞
发送行为。

## 运行测试

在 `common-vision-studio` 目录安装运行依赖：

```bash
python -m pip install -r requirements-dev.txt
```

运行全部测试：

```bash
python -m pytest -q gimbal_comm/tests
```

没有安装 GCC 时，`test_c_host` 会明确跳过；GCC CI 使用：

```bash
gcc -std=c11 -Wall -Wextra -Werror \
  -Igimbal_comm/firmware gimbal_comm/firmware/gimbal_protocol.c \
  gimbal_comm/firmware/gimbal_comm_app.c gimbal_comm/firmware/test_host.c \
  -o gimbal_comm_host_test
./gimbal_comm_host_test
```

异步测试使用截止时间轮询，不依赖固定短暂 `sleep()`。软件测试不覆盖 UART 电气特性、机械限位、
激光互锁或真实电机安全。

运行单个文件：

```bash
python -m unittest tests.test_protocol -v
python -m unittest tests.test_client_mock -v
```

如果当前 Python 版本不能把没有 `__init__.py` 的 `tests/` 作为模块导入，使用
发现模式或直接运行文件：

```bash
python tests/test_protocol.py
python tests/test_client_mock.py
```

## 当前覆盖范围

### `test_protocol.py`

| 测试 | 验证内容 |
|---|---|
| `test_crc_known_vector` | `"123456789"` 的 CRC 等于 `0x29B1` |
| `test_fragmented_packet_round_trip` | 一帧逐字节输入仍能还原控制载荷 |
| `test_crc_error_then_resynchronization` | 坏帧后能统计 CRC 错误并找到后续好帧 |
| `test_multiple_packets_in_one_read` | 一次输入多帧时保持完整顺序 |

### `test_client_mock.py`

当前验证 `GimbalClient` 使用 `MockTransport` 时能启动后台线程，并以非阻塞方式
写出正确的控制量、使能位和激光位。测试关闭了停止时急停，避免额外帧影响断言。

## `MockTransport` 用法

```python
from gimbal_comm import GimbalClient, GimbalCommConfig
from gimbal_comm.mock_transport import MockTransport


transport = MockTransport()
client = GimbalClient(
    GimbalCommConfig(
        port="mock",
        reconnect=False,
        estop_on_stop=False,
    ),
    transport=transport,
)
client.start()

try:
    # 获取客户端写出的原始协议字节。
    transmitted = transport.take_tx()

    # 把构造好的下位机响应注入客户端接收队列。
    transport.inject_rx(encoded_response)
finally:
    client.stop()
```

测试涉及后台线程时不要依赖固定的极短 `sleep()`。应设置合理截止时间，循环
等待明确状态，并在 `finally` 中停止客户端，避免守护线程影响其他测试。

## 建议补充的测试

- 控制量超出 `[-1, 1]` 时的裁剪；
- 空载荷、最大载荷和超长载荷处理；
- 协议版本不匹配和噪声帧头重新同步；
- ACK 成功、超时、非 OK 状态及 16 位序号回绕；
- 遥测和故障载荷解析、最新值属性和回调；
- 链路 `CONNECTING → CONNECTED → TIMED_OUT` 状态变化；
- 自动重连、串口短写和用户回调抛异常；
- `stop()` 默认发送急停及等待中的 ACK 被正确释放；
- Python 与 C 固件共享的黄金字节帧测试。

## 当前测试不覆盖

单元测试不能证明以下真实系统行为：

- UART 电平、波特率误差、接线和电磁干扰；
- pySerial/USB 驱动断线后的操作系统行为；
- MCU DMA 缓冲区生命周期和任务调度；
- 心跳丢失后的真实电机停车与激光关闭；
- 硬件急停、机械限位和故障互锁；
- 长时间高频控制与遥测压力。

这些内容需要台架集成测试。测试真实执行器前，应断开激光或使用安全替代负载，
并逐项验证下位机失效保护。

## C 代码检查

固件侧至少应开启严格警告编译：

```bash
gcc -std=c11 -Wall -Wextra -Werror \
    -Ifirmware \
    -c firmware/gimbal_protocol.c \
    -o /tmp/gimbal_protocol.o
```

更完整的移植和验收步骤见 [firmware/README.md](../firmware/README.md)。
