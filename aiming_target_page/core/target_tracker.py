from __future__ import annotations

import time

import numpy as np

from .config import TrackerConfig
from .homography import order_quad_points


class TargetTracker:
    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.config.validate()
        self._corners: np.ndarray | None = None
        self._confidence = 0.0
        self._lost_frames = 0
        self._last_time: float | None = None
        self._hit_streak = 0
        self.last_measurement_accepted = False
        self.rejection_reason: str | None = None

    def reset(self) -> None:
        self._corners = None
        self._confidence = 0.0
        self._lost_frames = 0
        self._last_time = None
        self._hit_streak = 0
        self.last_measurement_accepted = False
        self.rejection_reason = None

    @staticmethod
    def _area(corners: np.ndarray) -> float:
        x, y = corners[:, 0], corners[:, 1]
        return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) * 0.5

    def _plausible(self, ordered: np.ndarray) -> tuple[bool, str | None]:
        if self._corners is None:
            return True, None
        diagonal = float(np.linalg.norm(np.ptp(self._corners, axis=0)))
        jump = float(np.max(np.linalg.norm(ordered - self._corners, axis=1))) / max(diagonal, 1.0)
        if jump > self.config.max_corner_jump_ratio:
            return False, "corner_jump"
        previous_area = self._area(self._corners)
        current_area = self._area(ordered)
        change = abs(current_area / max(previous_area, 1e-6) - 1.0)
        if change > self.config.max_area_change_ratio:
            return False, "area_jump"
        return True, None

    def update(
        self,
        corners: np.ndarray | None,
        confidence: float,
        now: float | None = None,
    ) -> tuple[np.ndarray | None, bool, float, int]:
        current_time = time.monotonic() if now is None else float(now)
        self.last_measurement_accepted = False
        self.rejection_reason = None
        if corners is not None:
            try:
                ordered = order_quad_points(corners)
            except ValueError:
                corners = None
                self.rejection_reason = "invalid_corners"
            else:
                plausible, reason = self._plausible(ordered)
                if not plausible:
                    corners = None
                    self.rejection_reason = reason
                else:
                    self.last_measurement_accepted = True
            if corners is not None:
                if self._corners is None:
                    self._corners = ordered
                else:
                    alpha = float(np.clip(self.config.corner_smoothing_alpha, 0.0, 1.0))
                    self._corners = (alpha * ordered + (1.0 - alpha) * self._corners).astype(np.float32)
                self._confidence = float(np.clip(confidence, 0.0, 1.0))
                self._lost_frames = 0
                self._last_time = current_time
                self._hit_streak += 1
                confirmed = self._hit_streak >= self.config.min_confirmed_frames
                return self._corners.copy(), confirmed, self._confidence, 0

        self._lost_frames += 1
        age = float("inf") if self._last_time is None else max(0.0, current_time - self._last_time)
        if self._corners is not None and self._lost_frames <= self.config.max_lost_frames and age <= self.config.max_lost_seconds:
            self._confidence *= self.config.confidence_decay
            confirmed = self._hit_streak >= self.config.min_confirmed_frames
            return self._corners.copy(), confirmed, self._confidence, self._lost_frames
        lost_frames = self._lost_frames
        self.reset()
        return None, False, 0.0, lost_frames


class PointTracker:
    def __init__(self, alpha: float = 0.45) -> None:
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self._point: np.ndarray | None = None

    def reset(self) -> None:
        self._point = None

    def update(self, point: tuple[float, float] | None) -> tuple[float, float] | None:
        if point is None:
            return None
        current = np.asarray(point, dtype=np.float32)
        if self._point is None:
            self._point = current
        else:
            self._point = self.alpha * current + (1.0 - self.alpha) * self._point
        return float(self._point[0]), float(self._point[1])
