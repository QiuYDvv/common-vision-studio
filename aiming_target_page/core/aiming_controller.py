from __future__ import annotations

import time

import numpy as np

from .config import ControllerConfig
from .models import ControlCommand


class AimingController:
    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config or ControllerConfig()
        self.config.validate()
        self.reset()

    def reset(self) -> None:
        self._previous_error_u = 0.0
        self._previous_error_v = 0.0
        self._filtered_du = 0.0
        self._filtered_dv = 0.0
        self._previous_time: float | None = None
        self._stable_frames = 0
        self._locked = False
        self._previous_pan = 0.0
        self._previous_tilt = 0.0

    def update(
        self,
        error_u: float,
        error_v: float,
        *,
        target_valid: bool,
        now: float | None = None,
    ) -> ControlCommand:
        current_time = time.monotonic() if now is None else float(now)
        if not target_valid or not np.isfinite([error_u, error_v]).all():
            self.reset()
            return ControlCommand(0.0, 0.0, 0.0, 0.0, False, 0, 0.0)

        dt = 0.0
        derivative_u = derivative_v = 0.0
        if self._previous_time is not None:
            raw_dt = current_time - self._previous_time
            if raw_dt <= 0 or raw_dt > self.config.max_dt_seconds * 4:
                self._filtered_du = self._filtered_dv = 0.0
                self._stable_frames = 0
            else:
                dt = float(np.clip(raw_dt, self.config.min_dt_seconds, self.config.max_dt_seconds))
                derivative_u = (error_u - self._previous_error_u) / dt
                derivative_v = (error_v - self._previous_error_v) / dt

        alpha = float(np.clip(self.config.derivative_filter_alpha, 0.0, 1.0))
        self._filtered_du = alpha * derivative_u + (1.0 - alpha) * self._filtered_du
        self._filtered_dv = alpha * derivative_v + (1.0 - alpha) * self._filtered_dv

        pan_inside = abs(error_u) <= self.config.pan_deadband_px
        tilt_inside = abs(error_v) <= self.config.tilt_deadband_px
        pan_error = 0.0 if pan_inside else error_u
        tilt_error = 0.0 if tilt_inside else error_v
        if pan_inside:
            self._filtered_du *= 0.5
        if tilt_inside:
            self._filtered_dv *= 0.5

        pan = self.config.pan_sign * (self.config.pan_kp * pan_error + self.config.pan_kd * self._filtered_du)
        tilt = self.config.tilt_sign * (self.config.tilt_kp * tilt_error + self.config.tilt_kd * self._filtered_dv)
        if pan_inside:
            pan = 0.0
        if tilt_inside:
            tilt = 0.0
        pan = float(np.clip(pan, -self.config.pan_max_output, self.config.pan_max_output))
        tilt = float(np.clip(tilt, -self.config.tilt_max_output, self.config.tilt_max_output))

        # Bound command discontinuities before they reach the STM32.  Deadband
        # and invalid-target paths still go directly to zero for safety.
        allowed_step = self.config.max_output_step
        if dt > 0:
            allowed_step = min(allowed_step, self.config.max_slew_per_second * dt)
        if not pan_inside:
            pan = float(np.clip(pan, self._previous_pan - allowed_step, self._previous_pan + allowed_step))
        if not tilt_inside:
            tilt = float(np.clip(tilt, self._previous_tilt - allowed_step, self._previous_tilt + allowed_step))

        if abs(error_u) <= self.config.stable_error_px and abs(error_v) <= self.config.stable_error_px:
            self._stable_frames += 1
        else:
            self._stable_frames = 0
        if self._stable_frames >= self.config.stable_frames_required:
            self._locked = True
        elif abs(error_u) > self.config.unlock_error_px or abs(error_v) > self.config.unlock_error_px:
            self._locked = False
        locked = self._locked
        self._previous_error_u = float(error_u)
        self._previous_error_v = float(error_v)
        self._previous_time = current_time
        self._previous_pan = pan
        self._previous_tilt = tilt
        return ControlCommand(float(pan), float(tilt), float(error_u), float(error_v), locked, self._stable_frames, dt)
