from __future__ import annotations

import math
import time

from .config import HomographyConfig, RingPlannerConfig
from .models import RingPlan


class TimeBasedRingPlanner:
    def __init__(self, config: RingPlannerConfig | None = None, board: HomographyConfig | None = None) -> None:
        self.config = config or RingPlannerConfig()
        self.board = board or HomographyConfig()
        self.board.validate()
        self.config.validate(self.board)
        self._start_time: float | None = None

    @property
    def running(self) -> bool:
        return self._start_time is not None

    def start(self, now: float | None = None) -> None:
        self._start_time = time.monotonic() if now is None else float(now)

    def reset(self) -> None:
        self._start_time = None

    def restart(self, now: float | None = None) -> None:
        self.start(now)

    def sample(self, now: float | None = None) -> RingPlan:
        current_time = time.monotonic() if now is None else float(now)
        if self._start_time is None:
            self._start_time = current_time
        elapsed = max(0.0, current_time - self._start_time)
        ring_count = len(self.config.ring_radii_mm)
        segment_duration = self.config.dwell_seconds + self.config.seconds_per_ring
        total_duration = ring_count * segment_duration
        finished = False
        cycle_index = 0
        if self.config.loop:
            cycle_index = int(elapsed // total_duration)
            local_elapsed = elapsed % total_duration
        elif elapsed >= total_duration:
            finished = True
            local_elapsed = total_duration
        else:
            local_elapsed = elapsed

        if finished:
            ring_index = ring_count - 1
            radius = float(self.config.ring_radii_mm[ring_index])
            phase = 1.0
            angle = self._phase_to_angle(phase)
            return RingPlan(False, True, ring_index, ring_count, radius, phase, angle, self._point_on_ring(radius, angle), elapsed, cycle_index)

        ring_index = min(int(local_elapsed // segment_duration), ring_count - 1)
        time_in_segment = local_elapsed - ring_index * segment_duration
        radius = float(self.config.ring_radii_mm[ring_index])
        phase = 0.0 if time_in_segment <= self.config.dwell_seconds else min(1.0, (time_in_segment - self.config.dwell_seconds) / self.config.seconds_per_ring)
        angle = self._phase_to_angle(phase)
        return RingPlan(True, False, ring_index, ring_count, radius, phase, angle, self._point_on_ring(radius, angle), elapsed, cycle_index)

    def _phase_to_angle(self, phase: float) -> float:
        direction = -1.0 if self.config.clockwise else 1.0
        return math.radians(self.config.start_angle_deg) + direction * 2.0 * math.pi * phase

    def _point_on_ring(self, radius_mm: float, angle_rad: float) -> tuple[float, float]:
        center_x, center_y = self.board.center_mm
        return center_x + radius_mm * math.cos(angle_rad), center_y + radius_mm * math.sin(angle_rad)
