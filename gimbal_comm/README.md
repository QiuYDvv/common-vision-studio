# gimbal_comm

Raspberry Pi to gimbal MCU communication library. The wire protocol is the
Python protocol from `gimbal_comm-test` and is shared by the Python client,
the C reference firmware, and the control page.

## Control API

```python
comm.send_control(
    target_angle_deg=12.34,
    target_gz_dps=-5.67,
    motorR_target_velocity=50,
    motorL_target_velocity=-50,
    enable=True,
    laser_on=False,
)
```

`target_angle_deg` and `target_gz_dps` are physical command values. They are
encoded as signed `int32` centi-units (`value * 100`). Motor target velocities
are signed `int16`. The flags byte uses bit 0 for `ENABLE` and bit 1 for
`LASER_ON`.

The A4 vision pipeline still produces normalized `pan` and `tilt` values. The
control service maps them explicitly using `aiming_angle_scale_deg` and
`aiming_gz_scale_dps`, then applies configured left/right motor targets. The
normalized values are never written directly as a legacy pan/tilt payload.

## Telemetry

Telemetry contains twelve wire fields:

```text
target_angle_centi_deg, actual_angle_centi_deg,
target_gz_centi_dps, actual_gz_centi_dps,
motorR_target_velocity, motorR_actual_velocity,
motorL_target_velocity, motorL_actual_velocity,
status_flags, fault_code, uptime_ms, last_control_sequence
```

The Python model exposes the first four as `target_angle_deg`,
`actual_angle_deg`, `target_gz_dps`, and `actual_gz_dps`.

## Frame

All multi-byte fields are little-endian. A frame is:

```text
AA 55 | version u8 | command u8 | flags u8 | sequence u16 | length u16 |
payload | crc16
```

`CONTROL_SETPOINT` payload is exactly 13 bytes:

```text
int32 target_angle_centi_deg
int32 target_gz_centi_dps
int16 motorR_target_velocity
int16 motorL_target_velocity
uint8 flags
```

`TELEMETRY` payload is exactly 33 bytes and follows the field order listed in
the telemetry section. CRC is CRC-16/CCITT-FALSE over version through payload.

## Examples

```bash
python -m gimbal_comm.examples.communication_only \
  --clear-estop --send-control --enable \
  --target-angle-deg 12.34 --target-gz-dps -5.67 \
  --motor-r-target-velocity 50 --motor-l-target-velocity -50
```

For vision integration, configure the normalized-to-physical scales explicitly:

```bash
python -m gimbal_comm.examples.vision_integration \
  --angle-scale-deg 1.0 --gz-scale-dps 1.0 \
  --motor-r-target-velocity 0 --motor-l-target-velocity 0
```

## Safety

Heartbeat timeout, emergency-stop latching, output zeroing, and laser
authorization remain enforced by `GimbalClient` and `GimbalControlService`.
The MCU must provide an independent hardware failsafe and must not rely only
on the Raspberry Pi process.

## Tests

```bash
python -m pytest gimbal_comm/tests gimbal_control_page/tests aiming_target_page/tests -q
```

The C reference host test uses the same golden control frame as the Python
test suite. See [firmware/README.md](firmware/README.md) for the C build.
