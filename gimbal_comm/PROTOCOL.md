# Binary protocol reference

The wire format is intentionally independent of Python, STM32 HAL and MSPM0 DriverLib.
All multi-byte fields are little-endian and no compiler-native struct is transmitted directly.

## Header

| Offset | Size | Field |
|---:|---:|---|
| 0 | 1 | SOF0 = `0xAA` |
| 1 | 1 | SOF1 = `0x55` |
| 2 | 1 | Version |
| 3 | 1 | Command |
| 4 | 1 | Flags |
| 5 | 2 | Sequence |
| 7 | 2 | Payload length |
| 9 | N | Payload |
| 9+N | 2 | CRC16 |

The parser must accept fragmented reads and multiple frames in one read operation.
