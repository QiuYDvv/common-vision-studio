# Gimbal communication examples

These examples use the current `gimbal_comm-test` Python protocol:
`target_angle_deg`, `target_gz_dps`, right/left motor target velocity, and
the enable/laser flags. They do not use the old pan/tilt 5-byte payload.

## Serial smoke test

```bash
python -m gimbal_comm.examples.communication_only
```

To send an explicit command after checking the hardware state:

```bash
python -m gimbal_comm.examples.communication_only \
  --clear-estop --send-control --enable \
  --target-angle-deg 12.34 --target-gz-dps -5.67 \
  --motor-r-target-velocity 50 --motor-l-target-velocity -50
```

## Vision integration

```bash
python -m gimbal_comm.examples.vision_integration \
  --angle-scale-deg 1.0 --gz-scale-dps 1.0 \
  --motor-r-target-velocity 0 --motor-l-target-velocity 0
```

The vision pipeline still returns normalized `pan`/`tilt`; the example maps
those values to the new physical command fields using the supplied scales.
Production operation should use the shared `GimbalControlService`, which owns
command expiry, failsafe output, and laser authorization.
