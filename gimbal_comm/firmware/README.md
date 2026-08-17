# MCU firmware reference

This directory contains a portable C11 frame parser and communication
application reference. It is not a replacement for the MCU hardware safety
layer, motor driver, limit switches, or laser interlock.

## Control payload

`CONTROL_SETPOINT` is exactly 13 bytes, little-endian:

| Offset | Type | Field |
|---:|---|---|
| 0 | `int32` | `target_angle_centi_deg` |
| 4 | `int32` | `target_gz_centi_dps` |
| 8 | `int16` | `motorR_target_velocity` |
| 10 | `int16` | `motorL_target_velocity` |
| 12 | `uint8` | `flags` |

The angle and angular velocity values are centi-units. Flags bit 0 enables
motor control and bit 1 requests laser output. The platform callback must
perform its own range checks and must force all outputs off when `enable` is
false or the emergency-stop latch is active.

## Telemetry payload

`TELEMETRY` is exactly 33 bytes:

| Offset | Type | Field |
|---:|---|---|
| 0 | `int32` | `target_angle_centi_deg` |
| 4 | `int32` | `actual_angle_centi_deg` |
| 8 | `int32` | `target_gz_centi_dps` |
| 12 | `int32` | `actual_gz_centi_dps` |
| 16 | `int16` | `motorR_target_velocity` |
| 18 | `int16` | `motorR_actual_velocity` |
| 20 | `int16` | `motorL_target_velocity` |
| 22 | `int16` | `motorL_actual_velocity` |
| 24 | `uint16` | `status_flags` |
| 26 | `uint8` | `fault_code` |
| 27 | `uint32` | `uptime_ms` |
| 31 | `uint16` | `last_control_sequence` |

## Integration

Add `gimbal_protocol.h/.c` and `gimbal_comm_app.h/.c` to the MCU project,
provide the callbacks declared in `gimbal_comm_app.h`, feed received UART
bytes to `gimbal_comm_app_feed_rx`, and call `gimbal_comm_app_tick` from a
periodic task. The reference application latches emergency stop on startup,
heartbeat timeout, and invalid control state.

## Host test

```bash
gcc -std=c11 -Wall -Wextra -Werror -Ifirmware \
  firmware/gimbal_protocol.c firmware/gimbal_comm_app.c firmware/test_host.c \
  -o /tmp/gimbal_comm_host_test
/tmp/gimbal_comm_host_test
```

The host test includes the same 13-byte control golden frame used by the
Python protocol tests.
